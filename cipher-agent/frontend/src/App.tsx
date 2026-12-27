import { useCallback, useEffect, useRef, useState } from "react";
import { Info } from "lucide-react";
import Sidebar from "./components/Sidebar";
import NewRunView from "./components/NewRunView";
import LiveMonitorView from "./components/LiveMonitorView";
import ResultsDashboardView from "./components/ResultsDashboardView";
import CompareRunsView from "./components/CompareRunsView";
import type { HealthResponse, RunSummary, TabKey } from "./types/api";
import { ApiError, fetchHealth, fetchRuns } from "./api/client";

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return error instanceof Error ? error.message : String(error);
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [runsLoading, setRunsLoading] = useState(true);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<TabKey>("new");
  const mountedRef = useRef(true);

  const refreshAll = useCallback(async (showSpinner = false) => {
    if (showSpinner) setRunsLoading(true);
    try {
      const [healthData, runsData] = await Promise.all([
        fetchHealth(),
        fetchRuns(),
      ]);
      if (!mountedRef.current) return;
      setHealth(healthData);
      setHealthError(null);
      setRuns(Array.isArray(runsData) ? runsData : []);
    } catch (error) {
      if (!mountedRef.current) return;
      setHealthError(errorMessage(error));
    } finally {
      if (mountedRef.current && showSpinner) setRunsLoading(false);
    }
  }, []);

  const refreshRunsOnly = useCallback(async () => {
    try {
      const list = await fetchRuns();
      if (mountedRef.current && Array.isArray(list)) {
        setRuns(list);
      }
    } catch {
      // Sidebar polling surfaces persistent backend errors.
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void refreshAll(true);
    const timer = window.setInterval(() => {
      void refreshAll(false);
    }, 4000);
    return () => {
      mountedRef.current = false;
      window.clearInterval(timer);
    };
  }, [refreshAll]);

  const handleSelectRun = useCallback(
    (runId: string) => {
      setSelectedRunId(runId);
      const summary = runs.find((run) => run.run_id === runId);
      const isLive =
        health?.active_run_id === runId ||
        summary?.status === "RUNNING" ||
        summary?.status === "INTERRUPTED";
      setActiveTab(isLive ? "live" : "results");
    },
    [runs, health],
  );

  const handleSelectTab = useCallback(
    (tab: TabKey) => {
      setActiveTab(tab);
      if ((tab === "live" || tab === "results") && !selectedRunId && runs.length > 0) {
        setSelectedRunId(runs[0].run_id);
      }
    },
    [selectedRunId, runs],
  );

  const handleLaunched = useCallback(
    (runId: string) => {
      setSelectedRunId(runId);
      setActiveTab("live");
      void refreshAll(true);
    },
    [refreshAll],
  );

  const renderPlaceholder = () => (
    <div className="view">
      <div className="view-header">
        <div>
          <h1 className="view-title">
            <Info size={20} color="#1d4ed8" />
            未选择运行
          </h1>
          <div className="view-sub">请在左侧历史运行列表选择一个运行，或新建分析任务。</div>
        </div>
      </div>
      <section className="card placeholder-view">
        <div className="empty-state">
          <div className="empty-icon">
            <Info size={17} />
          </div>
          <div>
            <div className="empty-title">请选择历史运行</div>
            <div className="empty-desc">
              点击左侧「历史运行」中的任意条目即可切换到对应运行；若列表为空，请先在「新建分析」上传论文或源码并预检启动。
            </div>
          </div>
        </div>
      </section>
    </div>
  );

  return (
    <div className="app-shell">
      <Sidebar
        health={health}
        healthError={healthError}
        runs={runs}
        runsLoading={runsLoading}
        selectedRunId={selectedRunId}
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        onSelectRun={handleSelectRun}
        onRefreshRuns={() => {
          void refreshAll(true);
        }}
      />

      <main className="main">
        {activeTab === "new" ? (
          <NewRunView health={health} onLaunched={handleLaunched} />
        ) : null}
        {activeTab === "live" ? (
          selectedRunId ? (
            <LiveMonitorView
              key={`live-${selectedRunId}`}
              runId={selectedRunId}
              onRunChanged={refreshRunsOnly}
              onOpenResults={() => setActiveTab("results")}
            />
          ) : (
            renderPlaceholder()
          )
        ) : null}
        {activeTab === "results" ? (
          selectedRunId ? (
            <ResultsDashboardView
              key={`results-${selectedRunId}`}
              runId={selectedRunId}
              onRunsRefresh={refreshRunsOnly}
            />
          ) : (
            renderPlaceholder()
          )
        ) : null}
        {activeTab === "compare" ? <CompareRunsView runs={runs} /> : null}
      </main>
    </div>
  );
}
