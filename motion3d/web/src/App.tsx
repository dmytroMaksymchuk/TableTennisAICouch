import { MOCK } from "./api";
import { useRoute } from "./util/router";
import { HomePage } from "./components/HomePage";
import { ResultsPage } from "./components/ResultsPage";

export function App() {
  const route = useRoute();
  return (
    <div className="app">
      <header className="topbar">
        <a href="#/" className="brand">
          <span className="brand-dot" aria-hidden />
          motion3d
        </a>
        <span className="brand-sub">single-camera 3D stroke analysis</span>
        {MOCK && <span className="chip chip-warn" title="Data is synthetic; no backend is used">mock data</span>}
      </header>
      <main>{route.name === "job" ? <ResultsPage key={route.id} id={route.id} tab={route.tab} /> : <HomePage />}</main>
    </div>
  );
}
