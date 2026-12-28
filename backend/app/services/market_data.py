from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from app.core.config import settings

try:
    import akshare as ak
except Exception:  # pragma: no cover
    ak = None

try:
    import baostock as bs
except Exception:  # pragma: no cover
    bs = None


AI_STOCKS = [
    ("300308", "中际旭创"),
    ("300502", "新易盛"),
    ("300394", "天孚通信"),
    ("002463", "沪电股份"),
    ("603019", "中科曙光"),
    ("688256", "寒武纪"),
    ("688981", "中芯国际"),
    ("002281", "光迅科技"),
    ("603986", "兆易创新"),
    ("000977", "浪潮信息"),
]

EM_KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
EM_SPOT_URL = "https://82.push2.eastmoney.com/api/qt/clist/get"


@dataclass
class MarketBundle:
    stock_data: pd.DataFrame
    baseline_data: pd.DataFrame
    stock_meta: pd.DataFrame
    source_name: str
    benchmark_code: str


class MarketDataProvider:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.cache_dir = Path(settings.market_cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.feature_df = pd.read_csv(settings.fundamental_feature_file, dtype={"stock_code": str})
        self.feature_df["stock_code"] = self.feature_df["stock_code"].astype(str).str.zfill(6)
        self.feature_map = self.feature_df.set_index("stock_code").to_dict("index")
    def _get_json(self, url: str, params: dict, timeout: int = 20) -> dict:
        last_error: Exception | None = None
        for _ in range(3):
            try:
                session = requests.Session()
                session.trust_env = False
                session.headers.update(
                    {
                        "User-Agent": "Mozilla/5.0",
                        "Referer": "https://quote.eastmoney.com/",
                        "Accept": "application/json,text/plain,*/*",
                    }
                )
                resp = session.get(url, params=params, timeout=timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:  # pragma: no cover - network transient path
                last_error = exc
        if last_error is not None:
            raise last_error
        raise RuntimeError("unexpected request failure")

    def load_bundle(
        self,
        stock_pool: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        data_source: str | None = None,
        benchmark_code: str | None = None,
    ) -> MarketBundle:
        codes = [code.zfill(6) for code in (stock_pool or self.feature_df["stock_code"].tolist())]
        source = (data_source or settings.data_source).lower()
        start = (start_date or settings.default_start_date).replace("-", "")
        end = (end_date or settings.default_end_date).replace("-", "")
        benchmark = self._normalize_benchmark_code(benchmark_code or settings.default_benchmark_code)

        if source == "eastmoney":
            try:
                return self._load_eastmoney_bundle(codes, start, end, benchmark)
            except Exception:
                cached = self._load_cached_bundle(codes, start, end, benchmark)
                if cached is not None:
                    cached.source_name = "cache"
                    return cached
                return self._load_synthetic_bundle(codes, start, end, benchmark, source_name="synthetic-dr")

        if source == "akshare":
            try:
                return self._load_akshare_bundle(codes, start, end, benchmark)
            except Exception:
                try:
                    return self._load_eastmoney_bundle(codes, start, end, benchmark)
                except Exception:
                    cached = self._load_cached_bundle(codes, start, end, benchmark)
                    if cached is not None:
                        cached.source_name = "cache"
                        return cached
                    return self._load_synthetic_bundle(codes, start, end, benchmark, source_name="synthetic-dr")

        if source == "baostock":
            try:
                return self._load_baostock_bundle(codes, start, end, benchmark)
            except Exception:
                try:
                    return self._load_eastmoney_bundle(codes, start, end, benchmark)
                except Exception:
                    cached = self._load_cached_bundle(codes, start, end, benchmark)
                    if cached is not None:
                        cached.source_name = "cache"
                        return cached
                    return self._load_synthetic_bundle(codes, start, end, benchmark, source_name="synthetic-dr")

        if source == "cache":
            cached = self._load_cached_bundle(codes, start, end, benchmark)
            if cached is not None:
                cached.source_name = "cache"
                return cached
            return self._load_synthetic_bundle(codes, start, end, benchmark, source_name="synthetic-dr")

        return self._load_synthetic_bundle(codes, start, end, benchmark, source_name="synthetic")

    def _load_eastmoney_bundle(self, codes: list[str], start: str, end: str, benchmark_code: str) -> MarketBundle:
        spot_map = self._fetch_eastmoney_spot_map()
        rows: list[pd.DataFrame] = []
        meta_rows: list[dict] = []
        for code in codes:
            stock_df = self._fetch_eastmoney_stock(code, start, end, spot_map)
            rows.append(stock_df)
            meta_rows.append(self._build_meta_row(code, stock_df["stock_name"].iloc[0], spot_map))
            self._write_cache(code, stock_df)

        stock_df = pd.concat(rows, ignore_index=True).sort_values(["date", "stock_code"]).reset_index(drop=True)
        baseline = self._resolve_baseline(stock_df, start, end, benchmark_code)
        return MarketBundle(
            stock_data=stock_df,
            baseline_data=baseline,
            stock_meta=pd.DataFrame(meta_rows).drop_duplicates(subset=["stock_code"]),
            source_name="eastmoney",
            benchmark_code=benchmark_code,
        )

    def _load_akshare_bundle(self, codes: list[str], start: str, end: str, benchmark_code: str) -> MarketBundle:
        if ak is None:
            raise RuntimeError("akshare is not available")

        rows: list[pd.DataFrame] = []
        meta_rows: list[dict] = []
        spot_df = ak.stock_zh_a_spot_em()
        spot_df["代码"] = spot_df["代码"].astype(str).str.zfill(6)
        spot_map = spot_df.set_index("代码").to_dict("index")

        for code in codes:
            hist = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start, end_date=end, adjust="qfq")
            if hist is None or hist.empty:
                raise ValueError(f"akshare returned empty data for {code}")
            hist = hist.rename(
                columns={
                    "日期": "date",
                    "开盘": "open",
                    "收盘": "close",
                    "最高": "high",
                    "最低": "low",
                    "成交量": "volume",
                    "换手率": "turnover_rate",
                }
            )
            hist["date"] = pd.to_datetime(hist["date"])
            hist["stock_code"] = code
            hist["stock_name"] = spot_map.get(code, {}).get("名称", self.feature_map.get(code, {}).get("stock_name", code))
            base_market_value = float(spot_map.get(code, {}).get("总市值", self.feature_map.get(code, {}).get("total_market_value", 500)))
            last_close = float(hist["close"].iloc[-1]) if not hist.empty else 1.0
            hist["total_market_value"] = base_market_value * hist["close"] / max(last_close, 1e-6)
            feature = self.feature_map.get(code, {})
            hist["book_to_market"] = float(feature.get("book_to_market", 0.45))
            hist["profitability"] = float(feature.get("profitability", 0.12))
            selected = hist[
                [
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
                ]
            ].copy()
            rows.append(selected)
            meta_rows.append(self._build_meta_row(code, selected["stock_name"].iloc[0], spot_map))
            self._write_cache(code, selected)

        stock_df = pd.concat(rows, ignore_index=True).sort_values(["date", "stock_code"]).reset_index(drop=True)
        baseline = self._resolve_baseline(stock_df, start, end, benchmark_code)
        return MarketBundle(
            stock_data=stock_df,
            baseline_data=baseline,
            stock_meta=pd.DataFrame(meta_rows).drop_duplicates(subset=["stock_code"]),
            source_name="akshare",
            benchmark_code=benchmark_code,
        )

    def _load_baostock_bundle(self, codes: list[str], start: str, end: str, benchmark_code: str) -> MarketBundle:
        if bs is None:
            raise RuntimeError("baostock is not available")

        login = bs.login()
        if getattr(login, "error_code", "1") != "0":
            raise RuntimeError(f"baostock login failed: {getattr(login, 'error_msg', '')}")

        rows: list[pd.DataFrame] = []
        meta_rows: list[dict] = []
        try:
            for code in codes:
                stock_df = self._fetch_baostock_stock(code, start, end)
                rows.append(stock_df)
                meta_rows.append(self._build_meta_row(code, stock_df["stock_name"].iloc[0], {}))
                self._write_cache(code, stock_df)

            stock_df = pd.concat(rows, ignore_index=True).sort_values(["date", "stock_code"]).reset_index(drop=True)
            baseline = self._resolve_baostock_baseline(stock_df, start, end, benchmark_code)
            return MarketBundle(
                stock_data=stock_df,
                baseline_data=baseline,
                stock_meta=pd.DataFrame(meta_rows).drop_duplicates(subset=["stock_code"]),
                source_name="baostock",
                benchmark_code=benchmark_code,
            )
        finally:
            bs.logout()

    def _fetch_baostock_stock(self, code: str, start: str, end: str) -> pd.DataFrame:
        fields = "date,code,open,high,low,close,volume,turn,pctChg"
        rs = bs.query_history_k_data_plus(
            self._baostock_symbol(code),
            fields,
            start_date=f"{start[:4]}-{start[4:6]}-{start[6:8]}",
            end_date=f"{end[:4]}-{end[4:6]}-{end[6:8]}",
            frequency="d",
            adjustflag="2",
        )
        if getattr(rs, "error_code", "1") != "0":
            raise RuntimeError(f"baostock query failed for {code}: {getattr(rs, 'error_msg', '')}")
        records: list[list[str]] = []
        while rs.next():
            records.append(rs.get_row_data())
        if not records:
            raise ValueError(f"baostock returned empty data for {code}")
        df = pd.DataFrame(records, columns=rs.fields)
        feature = self.feature_map.get(code, {})
        stock_df = pd.DataFrame(
            {
                "date": pd.to_datetime(df["date"]),
                "stock_code": code,
                "stock_name": feature.get("stock_name", dict(AI_STOCKS).get(code, code)),
                "open": pd.to_numeric(df["open"], errors="coerce"),
                "high": pd.to_numeric(df["high"], errors="coerce"),
                "low": pd.to_numeric(df["low"], errors="coerce"),
                "close": pd.to_numeric(df["close"], errors="coerce"),
                "volume": pd.to_numeric(df["volume"], errors="coerce").fillna(0.0),
                "turnover_rate": pd.to_numeric(df["turn"], errors="coerce").fillna(0.0),
                "book_to_market": float(feature.get("book_to_market", 0.45)),
                "profitability": float(feature.get("profitability", 0.12)),
            }
        )
        stock_df = stock_df.dropna(subset=["open", "high", "low", "close"]).copy()
        market_value = float(feature.get("total_market_value", 500))
        last_close = float(stock_df["close"].iloc[-1]) if not stock_df.empty else 1.0
        stock_df["total_market_value"] = market_value * stock_df["close"] / max(last_close, 1e-6)
        return stock_df[
            [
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
            ]
        ].copy()

    def _resolve_baostock_baseline(self, stock_df: pd.DataFrame, start: str, end: str, benchmark_code: str) -> pd.DataFrame:
        if benchmark_code.upper() in {"AI_POOL", "AI_EQ", "AI_STOCK_POOL"}:
            baseline = self._build_average_baseline(stock_df)
            self._write_benchmark_cache(benchmark_code, baseline)
            return baseline
        baseline = self._fetch_baostock_index(benchmark_code, start, end)
        self._write_benchmark_cache(benchmark_code, baseline)
        return baseline

    def _fetch_baostock_index(self, benchmark_code: str, start: str, end: str) -> pd.DataFrame:
        fields = "date,code,open,high,low,close,volume,pctChg"
        rs = bs.query_history_k_data_plus(
            self._baostock_index_symbol(benchmark_code),
            fields,
            start_date=f"{start[:4]}-{start[4:6]}-{start[6:8]}",
            end_date=f"{end[:4]}-{end[4:6]}-{end[6:8]}",
            frequency="d",
        )
        if getattr(rs, "error_code", "1") != "0":
            raise RuntimeError(f"baostock index query failed for {benchmark_code}: {getattr(rs, 'error_msg', '')}")
        records: list[list[str]] = []
        while rs.next():
            records.append(rs.get_row_data())
        if not records:
            raise ValueError(f"baostock returned empty index data for {benchmark_code}")
        df = pd.DataFrame(records, columns=rs.fields)
        baseline = pd.DataFrame(
            {
                "date": pd.to_datetime(df["date"]),
                "baseline_close": pd.to_numeric(df["close"], errors="coerce"),
            }
        ).dropna(subset=["baseline_close"])
        baseline["baseline_return"] = baseline["baseline_close"].pct_change().fillna(0.0)
        baseline["baseline_nav"] = (1 + baseline["baseline_return"]).cumprod() - 1
        return baseline

    def _load_cached_bundle(self, codes: list[str], start: str, end: str, benchmark_code: str) -> MarketBundle | None:
        frames: list[pd.DataFrame] = []
        meta_rows: list[dict] = []
        for code in codes:
            cached_df = self._load_cached_stock(code, start, end)
            if cached_df is None:
                return None
            frames.append(cached_df)
            meta_rows.append(self._build_meta_row(code, cached_df["stock_name"].iloc[0], {}))

        stock_df = pd.concat(frames, ignore_index=True).sort_values(["date", "stock_code"]).reset_index(drop=True)
        baseline = self._load_cached_benchmark(benchmark_code, start, end)
        if baseline is None:
            baseline = self._build_average_baseline(stock_df)
        return MarketBundle(
            stock_data=stock_df,
            baseline_data=baseline,
            stock_meta=pd.DataFrame(meta_rows).drop_duplicates(subset=["stock_code"]),
            source_name="cache",
            benchmark_code=benchmark_code,
        )

    def _load_synthetic_bundle(
        self,
        codes: list[str],
        start: str,
        end: str,
        benchmark_code: str,
        source_name: str,
    ) -> MarketBundle:
        rng = np.random.default_rng(self.seed)
        dates = pd.bdate_range(start[:4] + "-" + start[4:6] + "-" + start[6:8], end[:4] + "-" + end[4:6] + "-" + end[6:8])

        stock_rows: list[dict] = []
        meta_rows: list[dict] = []
        for code in codes:
            feature = self.feature_map.get(code, {})
            name = feature.get("stock_name", dict(AI_STOCKS).get(code, code))
            base_price = rng.uniform(20, 180)
            base_size = float(feature.get("total_market_value", rng.uniform(300, 2000)))
            profitability = float(feature.get("profitability", rng.uniform(0.05, 0.30)))
            book_to_market = float(feature.get("book_to_market", rng.uniform(0.20, 0.90)))
            meta_rows.append(self._build_meta_row(code, name, {}))

            for date in dates:
                shock = rng.normal(0, 0.018)
                base_price *= 1 + shock
                base_size *= 1 + rng.normal(0, 0.004)
                close = max(base_price, 3)
                open_p = close * rng.uniform(0.985, 1.015)
                high = max(open_p, close) * rng.uniform(1.0, 1.03)
                low = min(open_p, close) * rng.uniform(0.97, 1.0)
                stock_rows.append(
                    {
                        "date": date,
                        "stock_code": code,
                        "stock_name": name,
                        "open": round(open_p, 2),
                        "high": round(high, 2),
                        "low": round(low, 2),
                        "close": round(close, 2),
                        "volume": int(rng.uniform(2e5, 2e6)),
                        "turnover_rate": round(rng.uniform(0.5, 8.0), 2),
                        "total_market_value": round(base_size, 2),
                        "book_to_market": round(book_to_market, 4),
                        "profitability": round(profitability, 4),
                    }
                )

        stock_df = pd.DataFrame(stock_rows).sort_values(["date", "stock_code"]).reset_index(drop=True)
        for code, code_df in stock_df.groupby("stock_code", sort=True):
            self._write_cache(str(code), code_df)
        baseline = self._build_average_baseline(stock_df)
        self._write_benchmark_cache(benchmark_code, baseline)
        return MarketBundle(
            stock_data=stock_df,
            baseline_data=baseline,
            stock_meta=pd.DataFrame(meta_rows).drop_duplicates(subset=["stock_code"]),
            source_name=source_name,
            benchmark_code=benchmark_code,
        )

    def _fetch_eastmoney_stock(self, code: str, start: str, end: str, spot_map: dict[str, dict]) -> pd.DataFrame:
        secid = self._infer_secid(code)
        params = {
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f116",
            "ut": "7eea3edcaed734bea9cbfc24409ed989",
            "klt": "101",
            "fqt": "1",
            "secid": secid,
            "beg": start,
            "end": end,
        }
        payload = self._get_json(EM_KLINE_URL, params=params)
        data = payload.get("data") or {}
        klines = data.get("klines") or []
        if not klines:
            raise ValueError(f"Eastmoney returned empty kline for {code}")

        rows = []
        feature = self.feature_map.get(code, {})
        market_value = float(spot_map.get(code, {}).get("总市值", feature.get("total_market_value", 500)))
        for line in klines:
            date, open_, close, high, low, volume, amount, amplitude, pctchg, chg, turnover, *_ = line.split(",")
            rows.append(
                {
                    "date": pd.to_datetime(date),
                    "stock_code": code,
                    "stock_name": data.get("name") or feature.get("stock_name", code),
                    "open": float(open_),
                    "high": float(high),
                    "low": float(low),
                    "close": float(close),
                    "volume": float(volume),
                    "turnover_rate": float(turnover or 0.0),
                    "total_market_value": market_value,
                    "book_to_market": float(feature.get("book_to_market", 0.45)),
                    "profitability": float(feature.get("profitability", 0.12)),
                }
            )
        df = pd.DataFrame(rows)
        if not df.empty and market_value > 0:
            last_close = float(df["close"].iloc[-1])
            df["total_market_value"] = market_value * df["close"] / max(last_close, 1e-6)
        return df

    def _fetch_eastmoney_index(self, benchmark_code: str, start: str, end: str) -> pd.DataFrame:
        secid = self._infer_index_secid(benchmark_code)
        params = {
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "ut": "7eea3edcaed734bea9cbfc24409ed989",
            "klt": "101",
            "fqt": "1",
            "secid": secid,
            "beg": start,
            "end": end,
        }
        payload = self._get_json(EM_KLINE_URL, params=params)
        data = payload.get("data") or {}
        klines = data.get("klines") or []
        if not klines:
            raise ValueError(f"Eastmoney returned empty index kline for {benchmark_code}")

        rows = []
        for line in klines:
            date, open_, close, high, low, *_ = line.split(",")
            rows.append(
                {
                    "date": pd.to_datetime(date),
                    "baseline_close": float(close),
                }
            )
        baseline = pd.DataFrame(rows)
        baseline["baseline_return"] = baseline["baseline_close"].pct_change().fillna(0.0)
        baseline["baseline_nav"] = (1 + baseline["baseline_return"]).cumprod() - 1
        self._write_benchmark_cache(benchmark_code, baseline)
        return baseline

    def _fetch_eastmoney_spot_map(self) -> dict[str, dict]:
        params = {
            "pn": "1",
            "pz": "5000",
            "po": "1",
            "np": "1",
            "fltt": "2",
            "invt": "2",
            "fid": "f3",
            "fs": "m:0 t:6,m:0 t:80,m:1 t:2,m:1 t:23",
            "fields": "f12,f14,f20",
        }
        payload = self._get_json(EM_SPOT_URL, params=params)
        diff = ((payload.get("data") or {}).get("diff")) or []
        return {
            str(item.get("f12", "")).zfill(6): {
                "名称": item.get("f14"),
                "总市值": float(item.get("f20") or 0),
            }
            for item in diff
        }

    def _resolve_baseline(self, stock_df: pd.DataFrame, start: str, end: str, benchmark_code: str) -> pd.DataFrame:
        if benchmark_code.upper() in {"AI_POOL", "AI_EQ", "AI_STOCK_POOL"}:
            baseline = self._build_average_baseline(stock_df)
            self._write_benchmark_cache(benchmark_code, baseline)
            return baseline
        return self._fetch_eastmoney_index(benchmark_code, start, end)

    def _build_average_baseline(self, stock_df: pd.DataFrame) -> pd.DataFrame:
        baseline = stock_df.groupby("date", as_index=False)["close"].mean().rename(columns={"close": "baseline_close"})
        baseline["baseline_return"] = baseline["baseline_close"].pct_change().fillna(0.0)
        baseline["baseline_nav"] = (1 + baseline["baseline_return"]).cumprod() - 1
        return baseline

    def _build_meta_row(self, code: str, name: str, spot_map: dict[str, dict]) -> dict:
        feature = self.feature_map.get(code, {})
        spot = spot_map.get(code, {})
        return {
            "stock_code": code,
            "stock_name": name,
            "industry": feature.get("industry", "AI"),
            "book_to_market": float(feature.get("book_to_market", 0.45)),
            "profitability": float(feature.get("profitability", 0.12)),
            "total_market_value": float(spot.get("总市值", feature.get("total_market_value", 500))),
        }

    @staticmethod
    def _infer_secid(code: str) -> str:
        if code.startswith(("6", "9")):
            return f"1.{code}"
        return f"0.{code}"

    @staticmethod
    def _infer_index_secid(code: str) -> str:
        if code.startswith("000"):
            return f"1.{code}"
        return f"0.{code}"

    @staticmethod
    def _baostock_symbol(code: str) -> str:
        if code.startswith(("6", "9")):
            return f"sh.{code}"
        return f"sz.{code}"

    @staticmethod
    def _baostock_index_symbol(code: str) -> str:
        if code.startswith(("000", "950", "931")):
            return f"sh.{code}"
        return f"sz.{code}"

    @staticmethod
    def _normalize_benchmark_code(code: str) -> str:
        code = str(code).strip()
        return code.zfill(6) if code.isdigit() else code.upper()

    def _cache_path(self, code: str) -> Path:
        return self.cache_dir / f"stock_{code}.csv"

    def _benchmark_cache_path(self, code: str) -> Path:
        return self.cache_dir / f"benchmark_{code}.csv"

    def _write_cache(self, code: str, stock_df: pd.DataFrame) -> None:
        stock_df.to_csv(self._cache_path(code), index=False)

    def _load_cached_stock(self, code: str, start: str, end: str) -> pd.DataFrame | None:
        cache_path = self._cache_path(code)
        if not cache_path.exists():
            return None
        df = pd.read_csv(cache_path, parse_dates=["date"], dtype={"stock_code": str})
        mask = (df["date"] >= pd.to_datetime(start)) & (df["date"] <= pd.to_datetime(end))
        filtered = df.loc[mask].copy()
        if filtered.empty:
            return None
        return filtered

    def _write_benchmark_cache(self, code: str, baseline_df: pd.DataFrame) -> None:
        baseline_df.to_csv(self._benchmark_cache_path(code), index=False)

    def _load_cached_benchmark(self, code: str, start: str, end: str) -> pd.DataFrame | None:
        cache_path = self._benchmark_cache_path(code)
        if not cache_path.exists():
            return None
        df = pd.read_csv(cache_path, parse_dates=["date"])
        mask = (df["date"] >= pd.to_datetime(start)) & (df["date"] <= pd.to_datetime(end))
        filtered = df.loc[mask].copy()
        if filtered.empty:
            return None
        return filtered
