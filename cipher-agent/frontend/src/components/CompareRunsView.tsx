import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  GitCompareArrows,
  Info,
  Loader2,
  RefreshCw,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  ArmResult,
  PeelProbeResult,
  RunDetail,
  RunSummary,
} from "../types/api";
import { ApiError, fetchRun } from "../api/client";
import {
  fmtCi,
  fmtInt,
  fmtNum,
  fmtPct,
  isFiniteNumber,
} from "../utils/format";
import { runStatusMeta, statusToneClass } from "../utils/status";
import { armColor } from "./Charts";

interface CompareRunsViewProps {
  runs: RunSummary[];
}

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return error instanceof Error ? error.message : String(error);
}

function bestInnovation1Arm(arms: ArmResult[] | undefined): ArmResult | null {
  if (!Array.isArray(arms)) return null;
  let best: ArmResult | null = null;
  for (const arm of arms) {
    const acc = isFiniteNumber(arm.test_acc) ? arm.test_acc : -Infinity;
    const bestAcc = best && isFiniteNumber(best.test_acc) ? best.test_acc : -Infinity;
    if (best === null || acc > bestAcc) {
      best = arm;
    }
  }
  return best;
}

function selectedCovK3(detail: RunDetail | undefined): number | null {
  if (!detail) return null;
  const selected =
    detail.innovation1_result?.selected_representation ??
    detail.topology_diagnosis?.selected_representation;
  if (!selected) return null;
  const candidates = detail.topology_diagnosis?.candidates;
  if (!Array.isArray(candidates)) return null;
  const candidate = candidates.find((item) => item.name === selected);
  const cov = candidate?.cov_score;
  return cov && isFiniteNumber(cov.cov_k3) ? cov.cov_k3 : null;
}

function bestPeelProbe(
  probes: PeelProbeResult[] | undefined,
): PeelProbeResult | null {
  if (!Array.isArray(probes)) return null;
  let best: PeelProbeResult | null = null;
  for (const probe of probes) {
    if (best === null) {
      best = probe;
      continue;
    }
    const exact = isFiniteNumber(probe.exact_block_acc)
      ? probe.exact_block_acc
      : -1;
    const bestExact = isFiniteNumber(best.exact_block_acc)
      ? best.exact_block_acc
      : -1;
    const bit = isFiniteNumber(probe.bit_acc) ? probe.bit_acc : -1;
    const bestBit = isFiniteNumber(best.bit_acc) ? best.bit_acc : -1;
    if (exact > bestExact || (exact === bestExact && bit > bestBit)) {
      best = probe;
    }
  }
  return best;
}

interface SeriesPoint {
  rounds: number;
  test_acc: number;
  test_bce: number;
  wilson_ci_low: number;
  wilson_ci_high: number;
  is_near_random: boolean;
}

interface Series {
  id: string;
  label: string;
  color: string;
  points: SeriesPoint[];
}

interface RoundsRow {
  rounds: number;
  [runId: string]: number | null;
}

interface MetaPoint {
  test_bce: number;
  wilson_ci_low: number;
  wilson_ci_high: number;
  is_near_random: boolean;
}

interface CompareTooltipItem {
  name?: string | number;
  value?: unknown;
  color?: string;
  dataKey?: string | number;
}

function CompareTooltip({
  active,
  payload,
  label,
  meta,
}: {
  active?: boolean;
  payload?: CompareTooltipItem[];
  label?: string | number;
  meta?: Record<string, MetaPoint>;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const items = payload.filter((item) => isFiniteNumber(item.value));
  if (items.length === 0) return null;
  const rounds = Number(label);
  return (
    <div className="chart-tooltip">
      <div className="tt-title">轮次 {Number.isFinite(rounds) ? rounds : String(label)}</div>
      {items.map((item, idx) => {
        const runId = String(item.dataKey ?? item.name ?? "");
        const point = meta?.[`${runId}|${rounds}`];
        return (
          <div key={`${runId}-${idx}`} style={{ marginTop: idx === 0 ? 0 : 8 }}>
            <div className="tt-row">
              <span className="tt-key">
                <span
                  className="tt-swatch"
                  style={{ background: item.color ?? "#1d4ed8" }}
                />
                {String(item.name ?? runId)}
              </span>
              <span className="tt-val">{fmtPct(item.value, 2)}</span>
            </div>
            {point ? (
              <>
                <div className="tt-row">
                  <span className="tt-key">Wilson 95% CI</span>
                  <span className="tt-val">
                    {fmtCi(point.wilson_ci_low, point.wilson_ci_high, 2)}
                  </span>
                </div>
                <div className="tt-row">
                  <span className="tt-key">TEST BCE</span>
                  <span className="tt-val">{fmtNum(point.test_bce, 4)}</span>
                </div>
                {point.is_near_random ? (
                  <div className="tt-row">
                    <span className="tt-key">标记</span>
                    <span className="tt-val">近随机边界</span>
                  </div>
                ) : null}
              </>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}

export default function CompareRunsView({ runs }: CompareRunsViewProps) {
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [details, setDetails] = useState<Record<string, RunDetail | undefined>>(
    {},
  );
  const [errors, setErrors] = useState<Record<string, string | undefined>>({});
  const [loadingMap, setLoadingMap] = useState<Record<string, boolean>>({});
  const [reloadNonce, setReloadNonce] = useState(0);
  const initializedRef = useRef(false);

  // Default-select the most recent 2-3 runs that have results, then keep the
  // user's choice stable across sidebar polling refreshes.
  useEffect(() => {
    if (runs.length === 0) return;
    setSelectedIds((prev) => {
      const available = new Set(runs.map((run) => run.run_id));
      if (!initializedRef.current) {
        initializedRef.current = true;
        const withResults = runs
          .filter((run) => run.has_innovation1 || run.has_innovation2)
          .slice(0, 3)
          .map((run) => run.run_id);
        if (withResults.length > 0) return withResults;
        return runs.slice(0, Math.min(2, runs.length)).map((run) => run.run_id);
      }
      const filtered = prev.filter((id) => available.has(id));
      return filtered.length === prev.length ? prev : filtered;
    });
  }, [runs]);

  const selectedKey = selectedIds.join("|");

  useEffect(() => {
    if (selectedIds.length === 0) {
      setLoadingMap({});
      return;
    }
    let cancelled = false;
    setLoadingMap((prev) => {
      const next = { ...prev };
      for (const id of selectedIds) next[id] = true;
      return next;
    });
    setErrors((prev) => {
      const next = { ...prev };
      for (const id of selectedIds) delete next[id];
      return next;
    });

    for (const id of selectedIds) {
      fetchRun(id)
        .then((detail) => {
          if (cancelled) return;
          setDetails((prev) => ({ ...prev, [id]: detail }));
        })
        .catch((error: unknown) => {
          if (cancelled) return;
          setErrors((prev) => ({ ...prev, [id]: errorMessage(error) }));
        })
        .finally(() => {
          if (cancelled) return;
          setLoadingMap((prev) => ({ ...prev, [id]: false }));
        });
    }
    return () => {
      cancelled = true;
    };
  }, [selectedKey, reloadNonce]);

  const toggleRun = (runId: string) => {
    setSelectedIds((prev) =>
      prev.includes(runId)
        ? prev.filter((id) => id !== runId)
        : [...prev, runId],
    );
  };

  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const selectedRuns = useMemo(
    () => runs.filter((run) => selectedSet.has(run.run_id)),
    [runs, selectedSet],
  );

  const series: Series[] = useMemo(() => {
    const list: Series[] = [];
    selectedRuns.forEach((run, idx) => {
      const detail = details[run.run_id];
      const scan = detail?.innovation2_result?.frontier_scan;
      if (!Array.isArray(scan) || scan.length === 0) return;
      const points = [...scan]
        .filter((point) => isFiniteNumber(point.rounds))
        .sort((a, b) => a.rounds - b.rounds)
        .map((point) => ({
          rounds: point.rounds,
          test_acc: isFiniteNumber(point.test_acc) ? point.test_acc : 0,
          test_bce: isFiniteNumber(point.test_bce) ? point.test_bce : 0,
          wilson_ci_low: isFiniteNumber(point.wilson_ci_low)
            ? point.wilson_ci_low
            : 0,
          wilson_ci_high: isFiniteNumber(point.wilson_ci_high)
            ? point.wilson_ci_high
            : 1,
          is_near_random: point.is_near_random === true,
        }));
      if (points.length === 0) return;
      list.push({
        id: run.run_id,
        label: run.cipher_name ? `${run.run_id} (${run.cipher_name})` : run.run_id,
        color: armColor(idx),
        points,
      });
    });
    return list;
  }, [selectedRuns, details]);

  const { chartRows, metaMap, roundsDomain } = useMemo(() => {
    const roundSet = new Set<number>();
    for (const item of series) {
      for (const point of item.points) roundSet.add(point.rounds);
    }
    const roundsList = [...roundSet].sort((a, b) => a - b);
    const meta: Record<string, MetaPoint> = {};
    for (const item of series) {
      for (const point of item.points) {
        meta[`${item.id}|${point.rounds}`] = {
          test_bce: point.test_bce,
          wilson_ci_low: point.wilson_ci_low,
          wilson_ci_high: point.wilson_ci_high,
          is_near_random: point.is_near_random,
        };
      }
    }
    const rows: RoundsRow[] = roundsList.map((rounds) => {
      const row: RoundsRow = { rounds };
      for (const item of series) {
        const point = item.points.find((p) => p.rounds === rounds);
        row[item.id] = point ? point.test_acc : null;
      }
      return row;
    });
    const domain: [number, number] =
      roundsList.length === 0
        ? [0.5, 1.5]
        : [
            Math.max(0.5, Math.min(...roundsList) - 0.4),
            Math.max(...roundsList) + 0.4,
          ];
    return { chartRows: rows, metaMap: meta, roundsDomain: domain };
  }, [series]);

  const hasFrontierData = series.length > 0 && chartRows.length > 0;

  return (
    <div className="view">
      <div className="view-header">
        <div>
          <h1 className="view-title">
            <GitCompareArrows size={20} color="#1d4ed8" />
            跨运行横向对比
          </h1>
          <div className="view-sub">
            勾选多个历史运行并排对比密码规格、创新 1 表示与 TEST
            准确率、创新 2 近随机边界与逆剥离结果，以及逐轮前沿叠加曲线。
          </div>
        </div>
        <div className="view-header-actions">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setDetails({});
              setReloadNonce((nonce) => nonce + 1);
            }}
            disabled={selectedIds.length === 0}
          >
            <RefreshCw size={13} /> 刷新对比数据
          </button>
        </div>
      </div>

      <section className="card">
        <div className="card-title-row">
          <div>
            <div className="card-title">选择参与对比的运行</div>
            <div className="card-sub">
              默认选中最近 2–3 个含创新 1/2 结果的运行；可随时勾选任意历史运行。
            </div>
          </div>
          <div className="card-tags">
            <span className="tag">已选 {selectedIds.length} / {runs.length}</span>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                setSelectedIds(
                  runs
                    .filter((run) => run.has_innovation1 || run.has_innovation2)
                    .slice(0, 3)
                    .map((run) => run.run_id),
                )
              }
            >
              选最近含结果运行
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setSelectedIds([])}
              disabled={selectedIds.length === 0}
            >
              清空选择
            </button>
          </div>
        </div>

        {runs.length === 0 ? (
          <div className="empty-state">
            <div className="empty-icon">
              <Info size={17} />
            </div>
            <div>
              <div className="empty-title">暂无历史运行可对比</div>
              <div className="empty-desc">
                请先在「新建分析」启动任务，或确认后端 runs 目录中已有运行记录。
              </div>
            </div>
          </div>
        ) : (
          <div className="selector-grid">
            {runs.map((run) => {
              const checked = selectedSet.has(run.run_id);
              const meta = runStatusMeta(run.status);
              return (
                <label
                  key={run.run_id}
                  className={`run-check ${checked ? "checked" : ""}`}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleRun(run.run_id)}
                  />
                  <span className="rc-body">
                    <span className="rc-id">{run.run_id}</span>
                    <span className="rc-meta">
                      <span>{run.cipher_name ?? "未识别算法"}</span>
                      <span className={statusToneClass(run.status)}>
                        {meta.label}
                      </span>
                      {run.has_innovation1 ? (
                        <span className="tag ok">Inn1</span>
                      ) : (
                        <span className="tag">无 Inn1</span>
                      )}
                      {run.has_innovation2 ? (
                        <span className="tag ok">Inn2</span>
                      ) : (
                        <span className="tag">无 Inn2</span>
                      )}
                    </span>
                  </span>
                </label>
              );
            })}
          </div>
        )}
      </section>

      <section className="card">
        <div className="card-title-row">
          <div>
            <div className="card-title">对比总表</div>
            <div className="card-sub">
              数据来自各运行最新 attempt 的只读 JSON 产物；缺失字段以「—」标注。
            </div>
          </div>
        </div>

        {selectedRuns.length === 0 ? (
          <div className="empty-state">
            <div className="empty-icon">
              <Info size={17} />
            </div>
            <div>
              <div className="empty-title">尚未选择任何运行</div>
              <div className="empty-desc">
                在上方勾选至少一个历史运行即可生成并排对比表与前沿叠加图。
              </div>
            </div>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>运行 run_id</th>
                  <th>算法</th>
                  <th>家族</th>
                  <th className="num">分组宽</th>
                  <th>KAT 状态</th>
                  <th>创新 1 选中表示</th>
                  <th className="num">Cov_k3</th>
                  <th className="num">最佳 TEST 准确率</th>
                  <th className="num">创新 2 r_rand</th>
                  <th className="num">公开逆混合</th>
                  <th>逆剥离最佳</th>
                  <th>融合臂</th>
                </tr>
              </thead>
              <tbody>
                {selectedRuns.map((run) => {
                  const detail = details[run.run_id];
                  const rowError = errors[run.run_id];
                  const rowLoading = loadingMap[run.run_id] === true;
                  const verified = detail?.verified_cipher;
                  const spec = verified?.spec;
                  const verification = verified?.verification;
                  const katStatus = verification?.kat_status ?? null;
                  const innovation1 = detail?.innovation1_result;
                  const innovation2 = detail?.innovation2_result;
                  const selectedRep =
                    innovation1?.selected_representation ??
                    detail?.topology_diagnosis?.selected_representation ??
                    null;
                  const covK3 = selectedCovK3(detail);
                  const bestArm = bestInnovation1Arm(innovation1?.arms);
                  const bestAcc =
                    bestArm && isFiniteNumber(bestArm.test_acc)
                      ? bestArm.test_acc
                      : null;
                  const nearRandom =
                    innovation2 && isFiniteNumber(innovation2.near_random_round)
                      ? innovation2.near_random_round
                      : null;
                  const publicUnmix =
                    innovation2 &&
                    innovation2.public_unmix_test_acc !== null &&
                    innovation2.public_unmix_test_acc !== undefined &&
                    isFiniteNumber(innovation2.public_unmix_test_acc)
                      ? innovation2.public_unmix_test_acc
                      : null;
                  const probe = bestPeelProbe(innovation2?.peel_probes);
                  const fusionArms = innovation2
                    ? Array.isArray(innovation2.arms)
                      ? innovation2.arms.length
                      : 0
                    : null;

                  return (
                    <tr key={run.run_id}>
                      <td className="mono cell-strong">{run.run_id}</td>
                      <td className="cell-strong">
                        {spec?.name ?? run.cipher_name ?? "—"}
                      </td>
                      <td className="mono">{spec?.family ?? "—"}</td>
                      <td className="num">
                        {spec && isFiniteNumber(spec.block_bits)
                          ? fmtInt(spec.block_bits)
                          : "—"}
                      </td>
                      <td>
                        {rowError ? (
                          <span className="tag bad" title={rowError}>
                            加载失败
                          </span>
                        ) : rowLoading && !detail ? (
                          <span className="loading-inline">
                            <Loader2 size={12} className="spin" /> 加载中
                          </span>
                        ) : katStatus ? (
                          <span
                            className={`tag ${
                              katStatus === "PASS" && verification?.passed
                                ? "ok"
                                : "warn"
                            }`}
                          >
                            {katStatus}
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="mono">{selectedRep ?? "—"}</td>
                      <td className="num">
                        {covK3 === null ? "—" : fmtNum(covK3, 4)}
                      </td>
                      <td className="num cell-strong">
                        {bestAcc === null ? (
                          "—"
                        ) : (
                          <>
                            {fmtPct(bestAcc, 2)}
                            {bestArm ? (
                              <div className="stat-sub">{bestArm.arm_name}</div>
                            ) : null}
                          </>
                        )}
                      </td>
                      <td className="num">
                        {nearRandom === null ? "—" : nearRandom}
                      </td>
                      <td className="num">
                        {publicUnmix === null ? "—" : fmtPct(publicUnmix, 2)}
                      </td>
                      <td>
                        {probe ? (
                          <>
                            <span className="mono">
                              {fmtPct(probe.exact_block_acc, 2)} exact
                            </span>{" "}
                            <span className={`tag ${probe.feasible ? "ok" : "bad"}`}>
                              {probe.feasible ? "可行" : "不可行"}
                            </span>
                            <div className="stat-sub">
                              bit_acc={fmtPct(probe.bit_acc, 2)} ·{" "}
                              {probe.peeler_kind} · k={probe.peel_rounds}
                            </div>
                          </>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="num">
                        {fusionArms === null
                          ? "—"
                          : fusionArms === 0
                            ? "0（已跳过）"
                            : fusionArms}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {Object.entries(errors).some(
          ([id, err]) => err && selectedSet.has(id),
        ) ? (
          <div className="error-box mt-12">
            <AlertTriangle size={15} className="icon" />
            <div>
              <div className="text-strong">部分运行详情加载失败</div>
              {Object.entries(errors)
                .filter(([id, err]) => err && selectedSet.has(id))
                .map(([id, err]) => (
                  <div key={id} className="mt-8 mono">
                    {id}: {err}
                  </div>
                ))}
            </div>
          </div>
        ) : null}
      </section>

      <section className="card">
        <div className="card-title-row">
          <div>
            <div className="card-title">创新 2 逐轮近随机前沿叠加对比</div>
            <div className="card-sub">
              各运行在不同轮次上的 TEST 准确率前沿；虚线为 50% 随机基线，悬停查看
              Wilson 95% CI 与 BCE。
            </div>
          </div>
          <div className="card-tags">
            <span className="tag">曲线 {series.length} 条</span>
          </div>
        </div>

        {!hasFrontierData ? (
          <div className="empty-state">
            <div className="empty-icon">
              <Info size={17} />
            </div>
            <div>
              <div className="empty-title">暂无可叠加的前沿扫描数据</div>
              <div className="empty-desc">
                所选运行均缺少 <code>innovation2_result.frontier_scan</code>{" "}
                数据，或仍在运行/加载中。可勾选已完成创新 2 的运行后重试。
              </div>
            </div>
          </div>
        ) : (
          <div className="chart-box tall" style={{ height: 360 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={chartRows}
                margin={{ top: 18, right: 26, left: 4, bottom: 10 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="rounds"
                  type="number"
                  domain={roundsDomain}
                  allowDecimals={false}
                  tick={{ fontSize: 11, fill: "#64748b" }}
                  label={{
                    value: "轮次 rounds",
                    position: "insideBottomRight",
                    offset: -2,
                    fontSize: 11,
                    fill: "#64748b",
                  }}
                />
                <YAxis
                  domain={[0, 1]}
                  ticks={[0, 0.25, 0.5, 0.75, 1]}
                  tick={{ fontSize: 11, fill: "#64748b" }}
                  width={64}
                  tickFormatter={(value) => fmtPct(value, 0)}
                />
                <Tooltip content={<CompareTooltip meta={metaMap} />} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <ReferenceLine
                  y={0.5}
                  stroke="#64748b"
                  strokeDasharray="5 4"
                  label={{
                    value: "50% 随机基线",
                    position: "insideBottomRight",
                    fontSize: 11,
                    fill: "#64748b",
                  }}
                />
                {series.map((item) => (
                  <Line
                    key={item.id}
                    type="monotone"
                    dataKey={item.id}
                    name={item.label}
                    stroke={item.color}
                    strokeWidth={2}
                    dot={{ r: 3 }}
                    activeDot={{ r: 5 }}
                    connectNulls
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>
    </div>
  );
}
