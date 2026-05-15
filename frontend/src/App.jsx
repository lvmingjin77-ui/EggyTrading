import { useEffect, useState } from "react";
import ASharePage from "./pages/ASharePage";
import OKXPage from "./pages/OKXPage";
import USStockPage from "./pages/USStockPage";

const MARKET_STORAGE_KEY = "eggy-active-market";

function App() {
  const [activeMarket, setActiveMarket] = useState(() => {
    return window.localStorage.getItem(MARKET_STORAGE_KEY) || "a_share";
  });

  useEffect(() => {
    window.localStorage.setItem(MARKET_STORAGE_KEY, activeMarket);
  }, [activeMarket]);

  return (
    <div className="market-shell">
      <header className="market-nav">
        <div>
          <h1>Eggy Quant Research Platform</h1>
          <p>集成 A 股、美股与 OKX 币圈三大实验台的一体化量化研究与回测平台。</p>
        </div>
        <div className="market-switch">
          <button
            type="button"
            className={activeMarket === "a_share" ? "market-tab active" : "market-tab"}
            onClick={() => setActiveMarket("a_share")}
          >
            A股实验台
          </button>
          <button
            type="button"
            className={activeMarket === "us_stock" ? "market-tab active" : "market-tab"}
            onClick={() => setActiveMarket("us_stock")}
          >
            美股实验台
          </button>
          <button
            type="button"
            className={activeMarket === "okx" ? "market-tab active" : "market-tab"}
            onClick={() => setActiveMarket("okx")}
          >
            OKX实验台
          </button>
        </div>
      </header>
      {activeMarket === "a_share" ? <ASharePage /> : null}
      {activeMarket === "us_stock" ? <USStockPage /> : null}
      {activeMarket === "okx" ? <OKXPage /> : null}
    </div>
  );
}

export default App;
