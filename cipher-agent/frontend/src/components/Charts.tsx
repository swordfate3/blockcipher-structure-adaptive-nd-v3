import { useMemo, useState } from "react";
import type { ReactNode } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  LabelList,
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
  EpochPoint,
  RoundScanPoint,
} from "../types/api";
import { fmtCi, fmtNum, fmtPct, isFiniteNumber } from "../utils/format";

export const ARM_COLORS = [
  "#1d4ed8",
  "#047857",
  "#b45309",
  "#6d28d9",
  "#be123c",
  "#0e7490",
  "#4d7c0f",
  "#a21caf",
  "#0369a1",
  "#9f1239",
];

export function armColor(index: number): string {
  return ARM_COLORS[index % ARM_COLORS.length];
}

function paddedDomain(
  values: number[],
  clampMin: number,
  clampMax: number | null,
): [number, number] {
  const finite = values.filter(isFiniteNumber);
  if (finite.length === 0) {
    return [clampMin, clampMax ?? clampMin + 1];
  }
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  const span = max - min;
  const pad = Math.max(0.01, span * 0.14);
  let low = Math.max(clampMin, min - pad);
  let high = clampMax !== null ? Math.min(clampMax, max + pad) : max + pad;
  if (high <= low) {
    high = low + 0.02;
  }
  return [low, high];
}

interface LearningArm {
  arm_name: string;
  learning_curve: EpochPoint[];
}

function buildCurveRows<T extends LearningArm>(
  arms: T[],
  pick: (point: EpochPoint) => number | null,
): { rows: Array<Record<string, number | null>>; names: string[] } {
  const epochSet = new Set<number>();
  for (const arm of arms) {
    const curve = Array.isArray(arm.learning_curve) ? arm.learning_curve : [];
    for (const point of curve) {
      if (isFiniteNumber(point.epoch)) epochSet.add(point.epoch);
    }
  }
  const epochs = [...epochSet].sort((a, b) => a - b);
  const names = arms.map((arm) => arm.arm_name);
  const rows = epochs.map((epoch) => {
    const row: Record<string, number | null> = { epoch };
    for (const arm of arms) {
      const curve = Array.isArray(arm.learning_curve) ? arm.learning_curve : [];
      const point = curve.find((p) => p.epoch === epoch);
      const value = point ? pick(point) : null;
      row[arm.arm_name] = isFiniteNumber(value) ? value : null;
    }
    return row;
  });
  return { rows, names };
}

interface TooltipItem {
  name?: string | number;
  value?: unknown;
  color?: string;
  payload?: unknown;
}

interface TooltipBaseProps {
  active?: boolean;
  payload?: TooltipItem[];
  label?: string | number;
}

function CurveTooltip({
  active,
  payload,
  label,
  metricLabel,
  isPercent,
}: TooltipBaseProps & { metricLabel: string; isPercent: boolean }) {
  if (!active || !payload || payload.length === 0) return null;
  const items = payload.filter((item) => isFiniteNumber(item.value));
  if (items.length === 0) return null;
  return (
    <div className="chart-tooltip">
      <div className="tt-title">
        {metricLabel} · epoch {String(label ?? "—")}
      </div>
      {items.map((item, idx) => (
        <div className="tt-row" key={`${String(item.name)}-${idx}`}>
          <span className="tt-key">
            <span
              className="tt-swatch"
              style={{ background: item.color ?? "#1d4ed8" }}
            />
            {String(item.name ?? "")}
          </span>
          <span className="tt-val">
            {isPercent
              ? fmtPct(item.value, 2)
              : fmtNum(item.value, 4)}
          </span>
        </div>
      ))}
    </div>
  );
}

interface LearningCurveChartProps {
  title: string;
  subtitle?: string;
  arms: LearningArm[];
  rightSlot?: ReactNode;
  heightClass?: string;
}

export function LearningCurveChart({
  title,
  subtitle,
  arms,
  rightSlot,
  heightClass,
}: LearningCurveChartProps) {
  const [metric, setMetric] = useState<"dev_acc" | "dev_bce">("dev_acc");
  const { rows, names } = useMemo(
    () =>
      buildCurveRows(arms, (point) =>
        metric === "dev_acc" ? point.dev_acc : point.dev_bce,
      ),
    [arms, metric],
  );
  const values = useMemo(
    () =>
      rows.flatMap((row) =>
        names
          .map((name) => row[name])
          .filter((value): value is number => isFiniteNumber(value)),
      ),
    [rows, names],
  );
  const hasData = rows.length > 0 && values.length > 0;
  const domain: [number, number] =
    metric === "dev_acc"
      ? paddedDomain(values, 0, 1)
      : paddedDomain(values, 0, null);
  const metricLabel = metric === "dev_acc" ? "DEV 准确率" : "DEV BCE";

  return (
    <div className="chart-card">
      <div className="chart-head">
        <div>
          <div className="chart-title">{title}</div>
          {subtitle ? <div className="chart-sub">{subtitle}</div> : null}
        </div>
        <div className="flex-row">
          {rightSlot}
          <div className="chart-toggle">
            <button
              type="button"
              className={metric === "dev_acc" ? "active" : ""}
              onClick={() => setMetric("dev_acc")}
            >
              DEV 准确率
            </button>
            <button
              type="button"
              className={metric === "dev_bce" ? "active" : ""}
              onClick={() => setMetric("dev_bce")}
            >
              DEV BCE
            </button>
          </div>
        </div>
      </div>
      {hasData ? (
        <div className={`chart-box ${heightClass ?? ""}`}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={rows}
              margin={{ top: 10, right: 16, left: 4, bottom: 6 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="epoch"
                type="number"
                allowDecimals={false}
                tick={{ fontSize: 11, fill: "#64748b" }}
                label={{
                  value: "epoch",
                  position: "insideBottomRight",
                  offset: -2,
                  fontSize: 11,
                  fill: "#64748b",
                }}
              />
              <YAxis
                domain={domain}
                tick={{ fontSize: 11, fill: "#64748b" }}
                width={64}
                tickFormatter={(value) =>
                  metric === "dev_acc"
                    ? fmtPct(value, 0)
                    : fmtNum(value, 2)
                }
              />
              <Tooltip
                content={
                  <CurveTooltip
                    metricLabel={metricLabel}
                    isPercent={metric === "dev_acc"}
                  />
                }
              />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {names.map((name, idx) => (
                <Line
                  key={name}
                  type="monotone"
                  dataKey={name}
                  name={name}
                  stroke={armColor(idx)}
                  strokeWidth={2}
                  dot={{ r: 2.5 }}
                  activeDot={{ r: 4 }}
                  connectNulls
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div className="chart-empty">暂无学习曲线数据</div>
      )}
    </div>
  );
}

interface TestBarRow {
  name: string;
  test_acc: number;
  test_bce: number;
  ci_low: number;
  ci_high: number;
  ci_err: [number, number];
}

function TestBarTooltip({ active, payload }: TooltipBaseProps) {
  if (!active || !payload || payload.length === 0) return null;
  const row = payload[0]?.payload as TestBarRow | undefined;
  if (!row) return null;
  return (
    <div className="chart-tooltip">
      <div className="tt-title">{row.name}</div>
      <div className="tt-row">
        <span className="tt-key">TEST 准确率</span>
        <span className="tt-val">{fmtPct(row.test_acc, 2)}</span>
      </div>
      <div className="tt-row">
        <span className="tt-key">Wilson 95% CI</span>
        <span className="tt-val">{fmtCi(row.ci_low, row.ci_high, 2)}</span>
      </div>
      <div className="tt-row">
        <span className="tt-key">TEST BCE</span>
        <span className="tt-val">{fmtNum(row.test_bce, 4)}</span>
      </div>
    </div>
  );
}

export function TestAccuracyBarChart({
  arms,
  title,
  subtitle,
}: {
  arms: ArmResult[];
  title: string;
  subtitle?: string;
}) {
  const rows: TestBarRow[] = useMemo(
    () =>
      arms.map((arm) => {
        const testAcc = isFiniteNumber(arm.test_acc) ? arm.test_acc : 0;
        const low = isFiniteNumber(arm.wilson_ci_low)
          ? arm.wilson_ci_low
          : testAcc;
        const high = isFiniteNumber(arm.wilson_ci_high)
          ? arm.wilson_ci_high
          : testAcc;
        return {
          name: arm.arm_name,
          test_acc: testAcc,
          test_bce: isFiniteNumber(arm.test_bce) ? arm.test_bce : 0,
          ci_low: low,
          ci_high: high,
          ci_err: [
            Math.max(0, testAcc - low),
            Math.max(0, high - testAcc),
          ] as [number, number],
        };
      }),
    [arms],
  );
  const domainValues = rows.flatMap((row) => [row.test_acc, row.ci_low, row.ci_high]);
  const domain = paddedDomain(domainValues, 0, 1);

  return (
    <div className="chart-card">
      <div className="chart-head">
        <div>
          <div className="chart-title">{title}</div>
          {subtitle ? <div className="chart-sub">{subtitle}</div> : null}
        </div>
      </div>
      {rows.length > 0 ? (
        <div className="chart-box">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={rows}
              margin={{ top: 26, right: 16, left: 4, bottom: 6 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="name"
                tick={{ fontSize: 11, fill: "#64748b" }}
                interval={0}
                angle={rows.length > 4 ? -18 : 0}
                textAnchor={rows.length > 4 ? "end" : "middle"}
                height={rows.length > 4 ? 52 : 30}
              />
              <YAxis
                domain={domain}
                tick={{ fontSize: 11, fill: "#64748b" }}
                width={64}
                tickFormatter={(value) => fmtPct(value, 0)}
              />
              <Tooltip content={<TestBarTooltip />} />
              <Bar
                dataKey="test_acc"
                name="TEST 准确率"
                fill="#1d4ed8"
                radius={[5, 5, 0, 0]}
                maxBarSize={64}
                isAnimationActive={false}
              >
                <ErrorBar
                  dataKey="ci_err"
                  width={6}
                  stroke="#0f172a"
                  strokeWidth={1.5}
                  isAnimationActive={false}
                />
                <LabelList
                  dataKey="test_acc"
                  position="top"
                  formatter={(value) => fmtPct(value, 1)}
                  style={{ fontSize: 11, fill: "#334155", fontFamily: "var(--mono)" }}
                />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div className="chart-empty">暂无测试准确率数据</div>
      )}
    </div>
  );
}

interface FrontierRow {
  rounds: number;
  test_acc: number;
  test_bce: number;
  wilson_ci_low: number;
  wilson_ci_high: number;
  is_near_random: boolean;
  ci_err: [number, number];
}

function FrontierTooltip({ active, payload }: TooltipBaseProps) {
  if (!active || !payload || payload.length === 0) return null;
  const row = payload[0]?.payload as FrontierRow | undefined;
  if (!row) return null;
  return (
    <div className="chart-tooltip">
      <div className="tt-title">
        轮次 {row.rounds}
        {row.is_near_random ? " · 近随机边界" : ""}
      </div>
      <div className="tt-row">
        <span className="tt-key">TEST 准确率</span>
        <span className="tt-val">{fmtPct(row.test_acc, 3)}</span>
      </div>
      <div className="tt-row">
        <span className="tt-key">Wilson 95% CI</span>
        <span className="tt-val">
          {fmtCi(row.wilson_ci_low, row.wilson_ci_high, 3)}
        </span>
      </div>
      <div className="tt-row">
        <span className="tt-key">TEST BCE</span>
        <span className="tt-val">{fmtNum(row.test_bce, 5)}</span>
      </div>
    </div>
  );
}

function FrontierDot(props: {
  cx?: number;
  cy?: number;
  payload?: { is_near_random?: boolean };
}) {
  const { cx, cy, payload } = props;
  if (!isFiniteNumber(cx) || !isFiniteNumber(cy)) return null;
  const nearRandom = payload?.is_near_random === true;
  return (
    <circle
      cx={cx}
      cy={cy}
      r={nearRandom ? 5.5 : 4}
      fill={nearRandom ? "#b45309" : "#1d4ed8"}
      stroke="#ffffff"
      strokeWidth={1.5}
    />
  );
}

export function FrontierChart({
  frontier,
  nearRandomRound,
  title,
  subtitle,
}: {
  frontier: RoundScanPoint[];
  nearRandomRound: number;
  title: string;
  subtitle?: string;
}) {
  const rows: FrontierRow[] = useMemo(() => {
    const scan = Array.isArray(frontier) ? frontier : [];
    return [...scan]
      .filter((point) => isFiniteNumber(point.rounds))
      .sort((a, b) => a.rounds - b.rounds)
      .map((point) => {
        const acc = isFiniteNumber(point.test_acc) ? point.test_acc : 0;
        const low = isFiniteNumber(point.wilson_ci_low)
          ? point.wilson_ci_low
          : acc;
        const high = isFiniteNumber(point.wilson_ci_high)
          ? point.wilson_ci_high
          : acc;
        return {
          rounds: point.rounds,
          test_acc: acc,
          test_bce: isFiniteNumber(point.test_bce) ? point.test_bce : 0,
          wilson_ci_low: low,
          wilson_ci_high: high,
          is_near_random: point.is_near_random === true,
          ci_err: [
            Math.max(0, acc - low),
            Math.max(0, high - acc),
          ] as [number, number],
        };
      });
  }, [frontier]);

  const roundsValues = useMemo(() => rows.map((row) => row.rounds), [rows]);
  const xDomain: [number, number] = useMemo(() => {
    if (roundsValues.length === 0) return [0.5, 1.5];
    const candidates = [...roundsValues];
    if (nearRandomRound > 0) candidates.push(nearRandomRound);
    const min = Math.min(...candidates);
    const max = Math.max(...candidates);
    return [Math.max(0.5, min - 0.4), max + 0.4];
  }, [roundsValues, nearRandomRound]);

  return (
    <div className="chart-card">
      <div className="chart-head">
        <div>
          <div className="chart-title">{title}</div>
          {subtitle ? <div className="chart-sub">{subtitle}</div> : null}
        </div>
      </div>
      {rows.length > 0 ? (
        <div className="chart-box tall">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={rows}
              margin={{ top: 16, right: 24, left: 4, bottom: 8 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="rounds"
                type="number"
                domain={xDomain}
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
              <Tooltip content={<FrontierTooltip />} />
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
              {nearRandomRound > 0 ? (
                <ReferenceLine
                  x={nearRandomRound}
                  stroke="#b45309"
                  strokeDasharray="4 4"
                  label={{
                    value: `r_rand = ${nearRandomRound}`,
                    position: "insideTopRight",
                    fontSize: 11,
                    fill: "#b45309",
                  }}
                />
              ) : null}
              <Line
                type="monotone"
                dataKey="test_acc"
                name="TEST 准确率"
                stroke="#1d4ed8"
                strokeWidth={2}
                dot={<FrontierDot />}
                activeDot={{ r: 5 }}
                isAnimationActive={false}
              >
                <ErrorBar
                  dataKey="ci_err"
                  width={6}
                  stroke="#64748b"
                  strokeWidth={1.2}
                  isAnimationActive={false}
                />
              </Line>
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div className="chart-empty">暂无逐轮前沿扫描数据</div>
      )}
    </div>
  );
}

export function PeelDriftChart({
  arms,
  title,
  subtitle,
}: {
  arms: LearningArm[];
  title: string;
  subtitle?: string;
}) {
  const { rows, names } = useMemo(
    () => buildCurveRows(arms, (point) => point.peel_exact_acc ?? null),
    [arms],
  );
  const values = useMemo(
    () =>
      rows.flatMap((row) =>
        names
          .map((name) => row[name])
          .filter((value): value is number => isFiniteNumber(value)),
      ),
    [rows, names],
  );
  const hasData = values.length > 0;
  const domain = paddedDomain(values, 0, 1);

  return (
    <div className="chart-card">
      <div className="chart-head">
        <div>
          <div className="chart-title">{title}</div>
          {subtitle ? <div className="chart-sub">{subtitle}</div> : null}
        </div>
      </div>
      {hasData ? (
        <div className="chart-box">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={rows}
              margin={{ top: 10, right: 16, left: 4, bottom: 6 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="epoch"
                type="number"
                allowDecimals={false}
                tick={{ fontSize: 11, fill: "#64748b" }}
              />
              <YAxis
                domain={domain}
                tick={{ fontSize: 11, fill: "#64748b" }}
                width={64}
                tickFormatter={(value) => fmtPct(value, 0)}
              />
              <Tooltip
                content={
                  <CurveTooltip
                    metricLabel="剥离整块精度 peel_exact_acc"
                    isPercent
                  />
                }
              />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {names.map((name, idx) => (
                <Line
                  key={name}
                  type="monotone"
                  dataKey={name}
                  name={name}
                  stroke={armColor(idx)}
                  strokeWidth={2}
                  dot={{ r: 2.5 }}
                  activeDot={{ r: 4 }}
                  connectNulls
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div className="chart-empty">暂无 peel_exact_acc 剥离整块精度记录</div>
      )}
    </div>
  );
}
