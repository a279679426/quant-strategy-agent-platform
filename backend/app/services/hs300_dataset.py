from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import baostock as bs
except Exception:  # pragma: no cover - dependency is validated by the caller
    bs = None


PRICE_COLUMNS = [
    "date",
    "stock_code",
    "stock_name",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "turnover_rate",
    "total_market_value",
    "book_to_market",
    "profitability",
    "active_member",
    "trade_status",
    "is_st",
]


@dataclass(frozen=True)
class HS300Dataset:
    stock_data: pd.DataFrame
    baseline_data: pd.DataFrame
    membership_snapshots: pd.DataFrame
    manifest: dict


class HS300DatasetBuilder:
    """Build a point-in-time HS300 dataset without synthetic fallbacks."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.price_path = self.output_dir / "prices.csv.gz"
        self.baseline_path = self.output_dir / "benchmark_000300.csv"
        self.membership_path = self.output_dir / "membership_snapshots.csv"
        self.manifest_path = self.output_dir / "manifest.json"
        self.raw_price_dir = self.output_dir / "raw_prices"
        self.raw_price_dir.mkdir(parents=True, exist_ok=True)

    def load_or_build(self, start_date: str, end_date: str, force: bool = False) -> HS300Dataset:
        if not force and all(
            path.exists()
            for path in [self.price_path, self.baseline_path, self.membership_path, self.manifest_path]
        ):
            dataset = self._load()
            self._validate(dataset, start_date, end_date)
            return dataset
        return self._build(start_date, end_date)

    def _load(self) -> HS300Dataset:
        stock_data = pd.read_csv(
            self.price_path,
            parse_dates=["date"],
            dtype={"stock_code": str, "is_st": str},
        )
        stock_data["stock_code"] = stock_data["stock_code"].str.zfill(6)
        baseline_data = pd.read_csv(self.baseline_path, parse_dates=["date"])
        membership = pd.read_csv(
            self.membership_path,
            parse_dates=["effective_date"],
            dtype={"stock_code": str},
        )
        membership["stock_code"] = membership["stock_code"].str.zfill(6)
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return HS300Dataset(stock_data, baseline_data, membership, manifest)

    def _build(self, start_date: str, end_date: str) -> HS300Dataset:
        if bs is None:
            raise RuntimeError("baostock is not installed; strict dataset construction cannot continue")

        login = bs.login()
        if getattr(login, "error_code", "1") != "0":
            raise RuntimeError(f"baostock login failed: {getattr(login, 'error_msg', '')}")
        try:
            if self.membership_path.exists() and self.baseline_path.exists():
                membership = pd.read_csv(
                    self.membership_path,
                    parse_dates=["effective_date"],
                    dtype={"stock_code": str},
                )
                membership["stock_code"] = membership["stock_code"].str.zfill(6)
                baseline = pd.read_csv(self.baseline_path, parse_dates=["date"])
            else:
                membership = self._fetch_membership_snapshots(start_date, end_date)
                baseline = self._fetch_index(start_date, end_date)
                membership.to_csv(self.membership_path, index=False)
                baseline.to_csv(self.baseline_path, index=False)
            trading_dates = set(pd.to_datetime(baseline["date"]).dt.normalize())
            name_map = (
                membership.sort_values("effective_date")
                .drop_duplicates("stock_code", keep="last")
                .set_index("stock_code")["stock_name"]
                .to_dict()
            )
            union_codes = sorted(membership["stock_code"].unique().tolist())
            frames: list[pd.DataFrame] = []
            failed: list[dict[str, str]] = []
            for index, code in enumerate(union_codes, start=1):
                try:
                    frame = self._load_or_fetch_stock(code, name_map.get(code, code), start_date, end_date)
                    frame = frame[frame["date"].dt.normalize().isin(trading_dates)].copy()
                    if frame.empty:
                        raise ValueError("no rows matched the HS300 trading calendar")
                    frames.append(frame)
                except Exception as exc:
                    failed.append({"stock_code": code, "error": f"{type(exc).__name__}: {exc}"})
                if index % 25 == 0 or index == len(union_codes):
                    print(
                        f"[hs300-data] downloaded {index}/{len(union_codes)}, failures={len(failed)}",
                        flush=True,
                    )
            if failed:
                raise RuntimeError(
                    "strict HS300 download failed; no partial/synthetic dataset was accepted: "
                    + json.dumps(failed[:10], ensure_ascii=False)
                )

            stock_data = pd.concat(frames, ignore_index=True)
            stock_data = self._attach_membership(stock_data, membership)
            # Fill missing valuation observations only with same-day cross-sectional medians.
            # This avoids backfilling early dates with future information.
            for column in ["profitability", "book_to_market", "total_market_value"]:
                daily_median = stock_data.groupby("date")[column].transform("median")
                stock_data[column] = stock_data[column].fillna(daily_median)
            stock_data = stock_data.sort_values(["date", "stock_code"]).reset_index(drop=True)
            manifest = self._build_manifest(stock_data, baseline, membership, start_date, end_date)

            stock_data.to_csv(self.price_path, index=False, compression="gzip")
            baseline.to_csv(self.baseline_path, index=False)
            membership.to_csv(self.membership_path, index=False)
            self.manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        finally:
            bs.logout()

        dataset = HS300Dataset(stock_data, baseline, membership, manifest)
        self._validate(dataset, start_date, end_date)
        return dataset

    def _fetch_membership_snapshots(self, start_date: str, end_date: str) -> pd.DataFrame:
        requested_dates = pd.date_range(start=start_date, end=end_date, freq="MS").tolist()
        requested_dates.extend([pd.Timestamp(start_date), pd.Timestamp(end_date)])
        snapshots: dict[tuple[pd.Timestamp, str], dict] = {}
        for requested in sorted(set(requested_dates)):
            rs = bs.query_hs300_stocks(requested.strftime("%Y-%m-%d"))
            if getattr(rs, "error_code", "1") != "0":
                raise RuntimeError(f"query_hs300_stocks failed for {requested.date()}: {rs.error_msg}")
            rows: list[list[str]] = []
            while rs.next():
                rows.append(rs.get_row_data())
            if len(rows) != 300:
                raise ValueError(f"expected 300 HS300 members for {requested.date()}, got {len(rows)}")
            for effective_date, symbol, name in rows:
                code = symbol.split(".")[-1].zfill(6)
                key = (pd.Timestamp(effective_date), code)
                snapshots[key] = {
                    "effective_date": pd.Timestamp(effective_date),
                    "stock_code": code,
                    "stock_name": name,
                    "source": "baostock.query_hs300_stocks",
                }
        result = pd.DataFrame(snapshots.values()).sort_values(["effective_date", "stock_code"])
        counts = result.groupby("effective_date")["stock_code"].nunique()
        if (counts != 300).any():
            raise ValueError("one or more deduplicated HS300 snapshots do not contain exactly 300 members")
        return result.reset_index(drop=True)

    def _fetch_index(self, start_date: str, end_date: str) -> pd.DataFrame:
        fields = "date,code,open,high,low,close,volume,pctChg"
        rs = bs.query_history_k_data_plus(
            "sh.000300",
            fields,
            start_date=start_date,
            end_date=end_date,
            frequency="d",
        )
        if getattr(rs, "error_code", "1") != "0":
            raise RuntimeError(f"HS300 index query failed: {rs.error_msg}")
        records: list[list[str]] = []
        while rs.next():
            records.append(rs.get_row_data())
        if not records:
            raise ValueError("baostock returned no HS300 index rows")
        raw = pd.DataFrame(records, columns=rs.fields)
        close = pd.to_numeric(raw["close"], errors="coerce")
        result = pd.DataFrame({"date": pd.to_datetime(raw["date"]), "close": close}).dropna()
        result["baseline_nav"] = result["close"] / float(result["close"].iloc[0]) - 1
        return result.reset_index(drop=True)

    def _fetch_stock(self, code: str, stock_name: str, start_date: str, end_date: str) -> pd.DataFrame:
        fields = "date,code,open,high,low,close,volume,turn,peTTM,pbMRQ,tradestatus,isST"
        symbol = ("sh." if code.startswith(("5", "6", "9")) else "sz.") + code
        rs = bs.query_history_k_data_plus(
            symbol,
            fields,
            start_date=start_date,
            end_date=end_date,
            frequency="d",
            adjustflag="2",
        )
        if getattr(rs, "error_code", "1") != "0":
            raise RuntimeError(f"history query failed for {code}: {rs.error_msg}")
        records: list[list[str]] = []
        while rs.next():
            records.append(rs.get_row_data())
        if not records:
            raise ValueError(f"baostock returned no rows for {code}")

        raw = pd.DataFrame(records, columns=rs.fields)
        numeric = {}
        for field in ["open", "high", "low", "close", "volume", "turn", "peTTM", "pbMRQ", "tradestatus"]:
            numeric[field] = pd.to_numeric(raw[field], errors="coerce")
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(raw["date"]),
                "stock_code": code,
                "stock_name": stock_name,
                "open": numeric["open"],
                "high": numeric["high"],
                "low": numeric["low"],
                "close": numeric["close"],
                "volume": numeric["volume"].fillna(0.0),
                "turnover_rate": numeric["turn"].fillna(0.0),
                "trade_status": numeric["tradestatus"].fillna(0).astype(int),
                "is_st": raw["isST"].fillna("0").astype(str),
            }
        ).dropna(subset=["open", "high", "low", "close"])

        pe = numeric["peTTM"].where(numeric["peTTM"] > 0)
        pb = numeric["pbMRQ"].where(numeric["pbMRQ"] > 0)
        frame["profitability"] = (1.0 / pe).replace([np.inf, -np.inf], np.nan)
        frame["book_to_market"] = (1.0 / pb).replace([np.inf, -np.inf], np.nan)
        turnover_fraction = (frame["turnover_rate"] / 100.0).replace(0, np.nan)
        float_shares = frame["volume"] / turnover_fraction
        frame["total_market_value"] = (frame["close"] * float_shares).replace([np.inf, -np.inf], np.nan)
        frame[["profitability", "book_to_market", "total_market_value"]] = (
            frame[["profitability", "book_to_market", "total_market_value"]]
            .ffill()
        )
        frame["active_member"] = 0
        return frame[PRICE_COLUMNS]

    def _load_or_fetch_stock(
        self,
        code: str,
        stock_name: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        cache_path = self.raw_price_dir / f"{code}.csv.gz"
        if cache_path.exists():
            cached = pd.read_csv(
                cache_path,
                parse_dates=["date"],
                dtype={"stock_code": str, "is_st": str},
            )
            cached["stock_code"] = cached["stock_code"].str.zfill(6)
            if (
                not cached.empty
                and cached["date"].min() >= pd.Timestamp(start_date)
                and cached["date"].max() <= pd.Timestamp(end_date)
                and cached["date"].max() >= pd.Timestamp(end_date) - pd.Timedelta(days=10)
            ):
                return cached[PRICE_COLUMNS]

        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                frame = self._fetch_stock(code, stock_name, start_date, end_date)
                frame.to_csv(cache_path, index=False, compression="gzip")
                return frame
            except Exception as exc:
                last_error = exc
                if attempt < 3:
                    self._reconnect()
                    time.sleep(0.5 * attempt)
        assert last_error is not None
        raise last_error

    @staticmethod
    def _reconnect() -> None:
        try:
            bs.logout()
        except Exception:
            pass
        time.sleep(0.5)
        login = bs.login()
        if getattr(login, "error_code", "1") != "0":
            raise RuntimeError(f"baostock reconnect failed: {getattr(login, 'error_msg', '')}")

    def _attach_membership(self, stock_data: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
        snapshot_dates = sorted(membership["effective_date"].drop_duplicates().tolist())
        members_by_date = {
            date: set(membership.loc[membership["effective_date"] == date, "stock_code"])
            for date in snapshot_dates
        }
        dates = stock_data["date"].to_numpy(dtype="datetime64[ns]")
        snapshot_array = np.array(snapshot_dates, dtype="datetime64[ns]")
        positions = np.searchsorted(snapshot_array, dates, side="right") - 1
        first_members = members_by_date[snapshot_dates[0]]
        active = []
        for code, position in zip(stock_data["stock_code"], positions):
            member_set = first_members if position < 0 else members_by_date[snapshot_dates[int(position)]]
            active.append(1 if code in member_set else 0)
        stock_data["active_member"] = active
        stock_data.loc[stock_data["trade_status"] != 1, "active_member"] = 0
        stock_data.loc[stock_data["is_st"].isin({"1", "true", "True"}), "active_member"] = 0
        return stock_data

    def _build_manifest(
        self,
        stock_data: pd.DataFrame,
        baseline: pd.DataFrame,
        membership: pd.DataFrame,
        start_date: str,
        end_date: str,
    ) -> dict:
        digest_source = pd.util.hash_pandas_object(
            stock_data[["date", "stock_code", "close", "active_member"]], index=False
        ).values.tobytes()
        return {
            "dataset_id": "hs300-point-in-time-baostock-2024-2026",
            "source": "Baostock public API",
            "source_mode": "strict-no-fallback-no-synthetic",
            "price_adjustment": "forward-adjusted (adjustflag=2)",
            "benchmark": "CSI 300 / sh.000300",
            "membership_sampling": "monthly query; Baostock effective dates retained",
            "factor_derivations": {
                "book_to_market": "1 / pbMRQ, positive observations only",
                "profitability": "positive earnings yield proxy: 1 / peTTM",
                "total_market_value": "float market value proxy: close * volume / (turnover_rate / 100)",
                "missing_values": "historical forward fill, then same-day cross-sectional median; no backward fill",
            },
            "start_date": start_date,
            "end_date": end_date,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "membership_snapshot_count": int(membership["effective_date"].nunique()),
            "union_stock_count": int(stock_data["stock_code"].nunique()),
            "price_row_count": int(len(stock_data)),
            "benchmark_row_count": int(len(baseline)),
            "active_observation_count": int(stock_data["active_member"].sum()),
            "minimum_stock_rows": int(stock_data.groupby("stock_code").size().min()),
            "maximum_stock_rows": int(stock_data.groupby("stock_code").size().max()),
            "sha256_core_observations": hashlib.sha256(digest_source).hexdigest(),
        }

    def _validate(self, dataset: HS300Dataset, start_date: str, end_date: str) -> None:
        stock_data = dataset.stock_data
        baseline = dataset.baseline_data
        required = set(PRICE_COLUMNS)
        missing = required.difference(stock_data.columns)
        if missing:
            raise ValueError(f"strict HS300 dataset is missing columns: {sorted(missing)}")
        if stock_data.empty or baseline.empty:
            raise ValueError("strict HS300 dataset is empty")
        if dataset.manifest.get("source_mode") != "strict-no-fallback-no-synthetic":
            raise ValueError("dataset manifest does not guarantee strict real-data mode")
        if dataset.manifest.get("start_date") != start_date or dataset.manifest.get("end_date") != end_date:
            raise ValueError("cached HS300 dataset date range does not match the requested experiment")
        if stock_data["stock_code"].nunique() < 300:
            raise ValueError("strict HS300 dataset contains fewer than 300 unique constituent stocks")
        benchmark_dates = set(pd.to_datetime(baseline["date"]).dt.normalize())
        invalid_dates = set(pd.to_datetime(stock_data["date"]).dt.normalize()).difference(benchmark_dates)
        if invalid_dates:
            raise ValueError("stock observations contain dates outside the official HS300 trading calendar")
        if stock_data.loc[stock_data["active_member"] == 1, "stock_code"].nunique() < 300:
            raise ValueError("active point-in-time membership never reaches 300 distinct stocks")
