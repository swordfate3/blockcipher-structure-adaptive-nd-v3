import {
  Activity,
  BarChart3,
  Brain,
  Cpu,
  FlaskConical,
  GitCompareArrows,
  PlusCircle,
  RefreshCw,
  Server,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import type {
  HealthResponse,
  RunSummary,
  TabKey,
} from "../types/api";
import { fmtTime } from "../utils/format";
import { runStatusMeta, statusToneClass } from "../utils/status";

interface SidebarProps {
  health: HealthResponse | null;
  healthError: string | null;
  runs: RunSummary[];
  runsLoading: boolean;
  selectedRunId: string | null;
  activeTab: TabKey;
  onSelectTab: (tab: TabKey) => void;
  onSelectRun: (runId: string) => void;
  onRefreshRuns: () => void;
}

const NAV_ITEMS: Array<{
  key: TabKey;
  label: string;
  icon: typeof PlusCircle;
}> = [
  { key: "new", label: "新建分析", icon: PlusCircle },
  { key: "live", label: "实时监控", icon: Activity },
  { key: "results", label: "结果看板", icon: BarChart3 },
  { key: "compare", label: "横向对比", icon: GitCompareArrows },
];

export default function Sidebar({
  health,
  healthError,
  runs,
  runsLoading,
  selectedRunId,
  activeTab,
  onSelectTab,
  onSelectRun,
  onRefreshRuns,
}: SidebarProps) {
  const llmOk = health?.llm_configured ?? false;
  const gpuOk = health?.cuda_available ?? false;
  const activeRun = health?.active_run_id ?? null;

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <div className="brand">
          <div className="brand-mark">
            <FlaskConical size={19} />
          </div>
          <div>
            <div className="brand-title">Cipher Agent</div>
            <div className="brand-sub">减轮分组密码科研分析工作台</div>
          </div>
        </div>

        <div className="health-panel">
          <div className="health-row" title={healthError ?? health?.runs_root ?? ""}>
            <Brain size={13} className="health-icon" />
            <span className="health-key">LLM</span>
            <span
              className={`health-val ${
                healthError ? "off" : llmOk ? "ok" : "warn"
              }`}
            >
              {healthError
                ? "后端离线"
                : health
                  ? llmOk
                    ? health.llm_model || "已配置"
                    : "前端自定义"
                  : "连接中…"}
            </span>
          </div>
          <div className="health-row" title={health?.runs_root ?? ""}>
            <Cpu size={13} className="health-icon" />
            <span className="health-key">GPU</span>
            <span className={`health-val ${gpuOk ? "ok" : "off"}`}>
              {gpuOk ? health?.gpu_name || "CUDA 可用" : "CPU / 无 CUDA"}
            </span>
          </div>
          <div className="health-row">
            <Server size={13} className="health-icon" />
            <span className="health-key">活跃任务</span>
            <span className={`health-val ${activeRun ? "run" : "off"}`}>
              {activeRun ? activeRun : "空闲"}
            </span>
          </div>
        </div>
      </div>

      <nav className="nav">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.key;
          return (
            <button
              key={item.key}
              type="button"
              className={`nav-item ${active ? "active" : ""}`}
              onClick={() => onSelectTab(item.key)}
            >
              <Icon size={16} />
              <span>{item.label}</span>
              {item.key === "compare" && runs.length > 0 ? (
                <span className="nav-count">{runs.length}</span>
              ) : null}
            </button>
          );
        })}
      </nav>

      <div className="sidebar-section-head">
        <span className="sidebar-section-title">历史运行</span>
        <button
          type="button"
          className="icon-btn"
          onClick={onRefreshRuns}
          title="刷新运行列表与健康状态"
        >
          <RefreshCw size={12} className={runsLoading ? "spin" : ""} />
          <span>{runsLoading ? "刷新中" : "刷新"}</span>
        </button>
      </div>

      <div className="run-list">
        {runs.length === 0 ? (
          <div className="run-list-empty">
            {healthError
              ? "无法读取运行列表，请确认后端服务已启动。"
              : runsLoading
                ? "正在加载历史运行…"
                : "暂无历史运行记录。"}
          </div>
        ) : (
          runs.map((run) => {
            const meta = runStatusMeta(run.status);
            const active = selectedRunId === run.run_id;
            return (
              <button
                key={run.run_id}
                type="button"
                className={`run-item ${active ? "active" : ""}`}
                onClick={() => onSelectRun(run.run_id)}
                title={`${run.run_id} · 创建于 ${fmtTime(run.created_at)}`}
              >
                <div className="run-item-top">
                  <span className="run-id">{run.run_id}</span>
                  <span className={statusToneClass(run.status)}>
                    {meta.tone === "running" ? <span className="pulse-dot" /> : null}
                    {meta.label}
                  </span>
                </div>
                <div className="run-cipher">
                  {run.cipher_name ?? "未识别算法 / 未完成抽取"}
                </div>
                <div className="run-meta">
                  <span className="meta-chip">attempts × {run.attempts_count}</span>
                  <span
                    className={`meta-chip ${run.manifest_valid ? "good" : "bad"}`}
                    title={run.manifest_valid ? "Manifest SHA-256 校验通过" : "Manifest 校验未通过或缺失"}
                  >
                    {run.manifest_valid ? (
                      <ShieldCheck size={12} />
                    ) : (
                      <ShieldAlert size={12} />
                    )}
                    {run.manifest_valid ? "SHA 校验通过" : "SHA 未通过"}
                  </span>
                  {run.has_innovation1 ? (
                    <span className="meta-chip">Inn1</span>
                  ) : null}
                  {run.has_innovation2 ? (
                    <span className="meta-chip">Inn2</span>
                  ) : null}
                  {run.interrupted && run.pending_gate ? (
                    <span className="meta-chip bad">{run.pending_gate}</span>
                  ) : null}
                </div>
              </button>
            );
          })
        )}
      </div>

      <div className="sidebar-footer">
        {health ? (
          <>
            <div>只读产物目录：</div>
            <div className="mono">{health.runs_root}</div>
          </>
        ) : (
          <div>
            <code>cipher-agent web --port 8765</code>
          </div>
        )}
      </div>
    </aside>
  );
}
