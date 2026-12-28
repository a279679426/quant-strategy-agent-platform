import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "A股量化研究智能体平台",
  description: "企业级量化研究智能体平台与回测评审工作台",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="zh-CN">
      <body>
        <header className="topbar">
          <div className="topbar-inner">
            <Link href="/" className="brand-lockup">
              <span className="brand-mark">AQ</span>
              <span>
                <strong>A-Share Research Agent</strong>
                <small>企业级量化研究智能体平台</small>
              </span>
            </Link>
            <nav className="topbar-nav">
              <Link href="/" className="nav-link">工作台</Link>
              <Link href="/experiments" className="nav-link">实验中心</Link>
              <Link href="/report" className="nav-link">报告中心</Link>
            </nav>
          </div>
        </header>
        {children}
      </body>
    </html>
  );
}
