import {
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Info, Loader2 } from "lucide-react";
import ErrorBoundary from "./components/ErrorBoundary";
import Sidebar from "./components/Sidebar";
import NewRunView from "./components/NewRunView";
import LiveMonitorView from "./components/LiveMonitorView";
import {
  loadInitialLlmFormState,
  type LlmFormState,
} from "./components/LlmConfigCard";
import type { HealthResponse, RunSummary, TabKey } from "./types/api";
import { ApiError, fetchHealth, fetchRuns } from "./api/client";

const ResultsDashboardView = lazy(
  () => import("./components/ResultsDashboardView"),
);
const CompareRunsView = lazy(() => import("./components/CompareRunsView"));

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return error instanceof Error ? error.message : String(error);
}

function parseHashRoute(hash: string): { tab: TabKey; runId: string | null } {
  const cleaned = hash.replace(/^#\/?/, "").trim();
  if (!cleaned) return { tab: "new", runId: null };
  const [head, ...rest] = cleaned.split("/");
  const runId = rest.length > 0 ? decodeURIComponent(rest.join("/")) : null;
  if (head === "live") return { tab: "live", runId: runId || null };
  if (head === "results") return { tab: "results", runId: runId || null };
  if (head === "compare") return { tab: "compare", runId: null };
  return { tab: "new", runId: null };
}

function formatHashRoute(tab: TabKey, runId: string | null): string {
  if ((tab === "live" || tab === "results") && runId) {
    return `#/${tab}/${encodeURIComponent(runId)}`;
  }
  return `#/${tab}`;
}

export default function App() {
  const initialRoute = useMemo(() => parseHashRoute(window.location.hash), []);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [runsLoading, setRunsLoading] = useState(true);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(
    initialRoute.runId,
  );
  const [activeTab, setActiveTab] = useState<TabKey>(initialRoute.tab);
  const [llmForm, setLlmForm] = useState<LlmFormState>(() =>
    loadInitialLlmFormState(),
  );
  const [llmExpanded, setLlmExpanded] = useState<boolean>(() => {
    const init = loadInitialLlmFormState();
    return init.mode === "custom" && !init.apiKey.trim();
  });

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

  // Sync URL hash with current tab and run_id.
  useEffect(() => {
    const target = formatHashRoute(activeTab, selectedRunId);
    if (window.location.hash !== target) {
      window.history.replaceState(null, "", target);
    }
  }, [activeTab, selectedRunId]);

  useEffect(() => {
    const onHashChange = () => {
      const parsed = parseHashRoute(window.location.hash);
      setActiveTab(parsed.tab);
      if (parsed.runId) {
        setSelectedRunId(parsed.runId);
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  // Adaptive visibility-aware polling: 4s when active/interrupted, 15s when idle, paused when hidden.
  const hasBusyActivity = useMemo(
    () =>
      Boolean(health?.active_run_id) ||
      runs.some((r) => r.status === "RUNNING" || r.status === "INTERRUPTED"),
    [health, runs],
  );

  useEffect(() => {
    mountedRef.current = true;
    void refreshAll(true);
    return () => {
      mountedRef.current = false;
    };
  }, [refreshAll]);

  useEffect(() => {
    const intervalMs = hasBusyActivity ? 4000 : 15000;
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        void refreshAll(false);
      }
    }, intervalMs);
    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        void refreshAll(false);
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [hasBusyActivity, refreshAll]);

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

  const handleOpenLlmSettings = useCallback(() => {
    setLlmExpanded(true);
    setActiveTab("new");
  }, []);

  const activeLlmLabel = useMemo(() => {
    if (llmForm.mode === "custom") {
      if (llmForm.apiKey.trim()) {
        return llmForm.model.trim() || "自定义已配置";
      }
      return "自定义（待填 Key）";
    }
    if (llmForm.mode === "pi") {
      return llmForm.model.trim() || "Pi 模型";
    }
    return health?.env_llm_configured ? health.llm_model : "环境变量";
  }, [llmForm, health]);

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

  const renderLazyFallback = (label: string) => (
    <div className="view">
      <section className="card">
        <div className="loading-inline">
          <Loader2 size={16} className="spin" /> 正在按需加载{label}…
        </div>
      </section>
    </div>
  );

  return (
    <div className="app-shell">
      <Sidebar
        health={health}
        healthError={healthError}
        activeLlmLabel={activeLlmLabel}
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
        <ErrorBoundary>
          {/* Keep NewRunView mounted so uploaded files & form edits persist across tabs */}
          <div style={{ display: activeTab === "new" ? undefined : "none" }}>
            <NewRunView
              health={health}
              llmForm={llmForm}
              onLlmFormChange={setLlmForm}
              llmExpanded={llmExpanded}
              onToggleLlmExpanded={() => setLlmExpanded((prev) => !prev)}
              onLaunched={handleLaunched}
            />
          </div>

          {activeTab === "live" ? (
            selectedRunId ? (
              <LiveMonitorView
                key={`live-${selectedRunId}`}
                runId={selectedRunId}
                health={health}
                llmForm={llmForm}
                onRunChanged={refreshRunsOnly}
                onOpenResults={() => setActiveTab("results")}
                onOpenLlmSettings={handleOpenLlmSettings}
              />
            ) : (
              renderPlaceholder()
            )
          ) : null}

          {activeTab === "results" ? (
            selectedRunId ? (
              <Suspense fallback={renderLazyFallback("结果看板")}>
                <ResultsDashboardView
                  key={`results-${selectedRunId}`}
                  runId={selectedRunId}
                  onRunsRefresh={refreshRunsOnly}
                />
              </Suspense>
            ) : (
              renderPlaceholder()
            )
          ) : null}

          {activeTab === "compare" ? (
            <Suspense fallback={renderLazyFallback("横向对比")}>
              <CompareRunsView runs={runs} />
            </Suspense>
          ) : null}
        </ErrorBoundary>
      </main>
    </div>
  );
}
