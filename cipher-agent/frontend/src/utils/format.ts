export function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

export function fmtPct(value: unknown, digits = 2): string {
  if (!isFiniteNumber(value)) {
    return "—";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

export function fmtNum(value: unknown, digits = 4): string {
  if (!isFiniteNumber(value)) {
    return "—";
  }
  return value.toFixed(digits);
}

export function fmtInt(value: unknown): string {
  if (!isFiniteNumber(value)) {
    return "—";
  }
  return Math.round(value).toLocaleString("en-US");
}

export function fmtDelta(value: unknown, digits = 4): string {
  if (!isFiniteNumber(value)) {
    return "—";
  }
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(digits)}`;
}

export function fmtCi(low: unknown, high: unknown, digits = 2): string {
  if (!isFiniteNumber(low) || !isFiniteNumber(high)) {
    return "—";
  }
  return `[${(low * 100).toFixed(digits)}%, ${(high * 100).toFixed(digits)}%]`;
}

export function fmtBytes(value: unknown): string {
  if (!isFiniteNumber(value)) {
    return "—";
  }
  if (value < 1024) {
    return `${value} B`;
  }
  if (value < 1024 * 1024) {
    return `${(value / 1024).toFixed(1)} KB`;
  }
  return `${(value / (1024 * 1024)).toFixed(2)} MB`;
}

export function shortHash(value: unknown, length = 12): string {
  if (typeof value !== "string" || value.length === 0) {
    return "—";
  }
  if (value.length <= length) {
    return value;
  }
  return `${value.slice(0, length)}…`;
}

export function fmtTime(value: unknown): string {
  if (typeof value !== "string" || !value) {
    return "—";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(
    date.getHours(),
  )}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

export function fmtVector(value: unknown, maxItems = 12): string {
  if (!Array.isArray(value)) {
    return "—";
  }
  if (value.length === 0) {
    return "[]";
  }
  const shown = value.slice(0, maxItems).map((item) => String(item));
  if (value.length > maxItems) {
    return `[${shown.join(", ")}, … 共 ${value.length} 项]`;
  }
  return `[${shown.join(", ")}]`;
}

export function boolLabel(value: unknown): string {
  if (value === true) return "是";
  if (value === false) return "否";
  return "—";
}

export function scalarText(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "boolean") return value ? "是" : "否";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "—";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}
