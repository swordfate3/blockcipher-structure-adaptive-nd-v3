import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FileText,
  Info,
  Loader2,
  Play,
  ShieldCheck,
  UploadCloud,
  X,
} from "lucide-react";
import type {
  ApiType,
  BudgetPolicy,
  CheckResponse,
  HealthResponse,
  PiModelInfo,
  ThinkingLevel,
  WebLLMOptions,
} from "../types/api";
import {
  ApiError,
  createRun,
  fetchPresets,
  postCheck,
} from "../api/client";
import { fmtBytes, fmtInt, scalarText } from "../utils/format";

interface NewRunViewProps {
  health: HealthResponse | null;
  onLaunched: (runId: string) => void;
}

const INPUT_SUFFIXES = [
  ".pdf",
  ".py",
  ".c",
  ".h",
  ".cpp",
  ".hpp",
  ".cc",
  ".cxx",
  ".hh",
  ".hxx",
  ".txt",
  ".md",
];
const RUN_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
const HEX_RE = /^(0[xX])?[0-9a-fA-F]+$/;

const PRESET_ORDER = ["smoke", "screen", "formal"];
const PRESET_LABELS: Record<string, { title: string; desc: string }> = {
  smoke: { title: "快速冒烟", desc: "demo_fast 演示参数" },
  screen: { title: "筛选扫描", desc: "screen 中等预算" },
  formal: { title: "正式拟合", desc: "formal 完整预算" },
};
const THINKING_OPTIONS: Array<{ value: "" | ThinkingLevel; label: string }> = [
  { value: "", label: "默认" },
  { value: "off", label: "off" },
  { value: "minimal", label: "minimal" },
  { value: "low", label: "low" },
  { value: "medium", label: "medium" },
  { value: "high", label: "high" },
  { value: "xhigh", label: "xhigh" },
  { value: "max", label: "max" },
];
const CONTEXT_WINDOW_PRESETS: Array<{ label: string; value: number }> = [
  { label: "128K", value: 131072 },
  { label: "256K", value: 262144 },
  { label: "512K", value: 524288 },
  { label: "1M", value: 1048576 },
];

function fmtTokenCount(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "默认";
  if (value >= 1_000_000) {
    const m = value / 1_048_576;
    return Math.abs(m - Math.round(m)) < 0.05
      ? `${Math.round(m)}M`
      : `${(value / 1_000_000).toFixed(2)}M`;
  }
  if (value >= 1024) {
    return `${Math.round(value / 1024)}K`;
  }
  return String(value);
}

function piModelKey(model: PiModelInfo): string {
  return `${model.provider}::${model.model_id}`;
}

function makeDefaultRunId(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, "0");
  const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(
    d.getHours(),
  )}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  const rand = Math.random().toString(36).slice(2, 5);
  return `web-${stamp}-${rand}`;
}

function normalizeDevice(device: string): string {
  if (device === "cpu") return "cpu";
  if (device === "cuda") return "cuda:0";
  return device;
}

function hasAllowedSuffix(name: string, allowed: string[]): boolean {
  const lower = name.toLowerCase();
  return allowed.some((suffix) => lower.endsWith(suffix));
}

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.message;
  }
  return error instanceof Error ? error.message : String(error);
}

export default function NewRunView({ health, onLaunched }: NewRunViewProps) {
  const [presets, setPresets] = useState<Record<string, BudgetPolicy> | null>(
    null,
  );
  const [presetsError, setPresetsError] = useState<string | null>(null);
  const [presetName, setPresetName] = useState<string>("");
  const [budget, setBudget] = useState<BudgetPolicy | null>(null);

  const [inputFile, setInputFile] = useState<File | null>(null);
  const [katFile, setKatFile] = useState<File | null>(null);
  const [inputFileError, setInputFileError] = useState<string | null>(null);
  const [katFileError, setKatFileError] = useState<string | null>(null);
  const [dragInput, setDragInput] = useState(false);
  const [dragKat, setDragKat] = useState(false);

  const inputRef = useRef<HTMLInputElement | null>(null);
  const katRef = useRef<HTMLInputElement | null>(null);
  const piDefaultAppliedRef = useRef(false);

  const [runId, setRunId] = useState<string>(() => makeDefaultRunId());

  const [trainSamples, setTrainSamples] = useState("256");
  const [devSamples, setDevSamples] = useState("64");
  const [testSamples, setTestSamples] = useState("64");
  const [epochs, setEpochs] = useState("2");
  const [rounds, setRounds] = useState("");
  const [inputDiff, setInputDiff] = useState("");
  const [usePiDsFlash, setUsePiDsFlash] = useState(false);

  const [selectedPiKey, setSelectedPiKey] = useState<string>("");
  const [llmModelCustom, setLlmModelCustom] = useState<string>("");
  const [llmApiType, setLlmApiType] = useState<ApiType>("openai-completions");
  const [thinkingLevel, setThinkingLevel] = useState<"" | ThinkingLevel>("");
  const [contextWindow, setContextWindow] = useState<string>("");
  const [maxTokens, setMaxTokens] = useState<string>("");
  const [maxSourceChars, setMaxSourceChars] = useState<string>("");
  const [temperature, setTemperature] = useState<string>("0");
  const [timeoutSec, setTimeoutSec] = useState<string>("300");
  const [maxRetries, setMaxRetries] = useState<string>("3");
  const piModelInitRef = useRef(false);

  const [checkLoading, setCheckLoading] = useState(false);
  const [checkResult, setCheckResult] = useState<CheckResponse | null>(null);
  const [launchLoading, setLaunchLoading] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [checkError, setCheckError] = useState<string | null>(null);
  const [launchError, setLaunchError] = useState<string | null>(null);

  // Load the real preset budgets from /api/v1/presets (fallback to health.presets).
  useEffect(() => {
    let cancelled = false;
    fetchPresets()
      .then((data) => {
        if (cancelled) return;
        if (data && Object.keys(data).length > 0) {
          setPresets(data);
        }
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        setPresetsError(errorMessage(error));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (presets === null && health?.presets) {
      const keys = Object.keys(health.presets);
      if (keys.length > 0) {
        setPresets(health.presets);
      }
    }
  }, [health, presets]);

  // When the backend has no environment API key but a local Pi deepseek-flash
  // configuration is available, default the switch on once (user may uncheck).
  useEffect(() => {
    if (!health || piDefaultAppliedRef.current) return;
    if (
      health.pi_ds_flash_configured === true &&
      health.env_llm_configured === false
    ) {
      piDefaultAppliedRef.current = true;
      setUsePiDsFlash(true);
    }
  }, [health]);

  const applyPreset = useCallback(
    (name: string, source: Record<string, BudgetPolicy>) => {
      const raw = source[name];
      if (!raw) return;
      const next: BudgetPolicy = {
        ...raw,
        device: normalizeDevice(raw.device || "cpu"),
      };
      setPresetName(name);
      setBudget(next);
      setTrainSamples(String(next.train_samples));
      setDevSamples(String(next.dev_samples));
      setTestSamples(String(next.test_samples));
      setEpochs(String(next.epochs));
      setCheckResult(null);
      setCheckError(null);
      setLaunchError(null);
      setFormError(null);
    },
    [],
  );

  const presetNames = useMemo(() => {
    if (!presets) return [];
    const keys = Object.keys(presets);
    const ordered = PRESET_ORDER.filter((name) => keys.includes(name));
    const rest = keys.filter((name) => !PRESET_ORDER.includes(name)).sort();
    return [...ordered, ...rest];
  }, [presets]);

  useEffect(() => {
    if (!budget && presets && presetNames.length > 0) {
      const initial = presetNames.includes("smoke") ? "smoke" : presetNames[0];
      applyPreset(initial, presets);
    }
  }, [budget, presets, presetNames, applyPreset]);

  const piModels = useMemo(() => health?.pi_models ?? [], [health]);
  const piAvailable =
    health?.pi_ds_flash_configured === true || piModels.length > 0;
  const effectiveUsePi = usePiDsFlash && piAvailable;

  const selectedPiModel = useMemo(
    () => piModels.find((item) => piModelKey(item) === selectedPiKey) ?? null,
    [piModels, selectedPiKey],
  );

  const piModelsByProvider = useMemo(() => {
    const groups: Array<{ provider: string; models: PiModelInfo[] }> = [];
    const indexMap = new Map<string, number>();
    for (const model of piModels) {
      const idx = indexMap.get(model.provider);
      if (idx === undefined) {
        indexMap.set(model.provider, groups.length);
        groups.push({ provider: model.provider, models: [model] });
      } else {
        groups[idx].models.push(model);
      }
    }
    return groups;
  }, [piModels]);

  const applyPiModelSelection = useCallback((model: PiModelInfo) => {
    setSelectedPiKey(piModelKey(model));
    setLlmModelCustom(model.model_id);
    setLlmApiType(model.api ?? "openai-completions");
    setContextWindow(
      model.context_window !== null ? String(model.context_window) : "",
    );
    setMaxTokens(model.max_tokens !== null ? String(model.max_tokens) : "");
    setThinkingLevel((prev) => {
      if (
        prev !== "" &&
        model.thinking_levels.length > 0 &&
        !model.thinking_levels.includes(prev)
      ) {
        return "";
      }
      return prev;
    });
    setCheckResult(null);
  }, []);

  useEffect(() => {
    if (piModelInitRef.current || piModels.length === 0) return;
    piModelInitRef.current = true;
    const preferred =
      piModels.find(
        (m) => m.provider === "subopenai" && m.model_id === "deepseek-flash",
      ) ?? piModels[0];
    if (preferred) {
      applyPiModelSelection(preferred);
    }
  }, [piModels, applyPiModelSelection]);

  const patchBudget = (patch: Partial<BudgetPolicy>) => {
    setBudget((prev) => (prev ? { ...prev, ...patch } : prev));
    setCheckResult(null);
  };

  const acceptInputFile = (file: File | null) => {
    setFormError(null);
    if (!file) {
      setInputFile(null);
      return;
    }
    if (!hasAllowedSuffix(file.name, INPUT_SUFFIXES)) {
      setInputFile(null);
      setInputFileError(
        `不支持的文件类型：${file.name}（允许 PDF 或 .py/.c/.cpp/.txt 等源码文本）`,
      );
      return;
    }
    setInputFileError(null);
    setInputFile(file);
    setCheckResult(null);
  };

  const acceptKatFile = (file: File | null) => {
    setFormError(null);
    if (!file) {
      setKatFile(null);
      return;
    }
    if (!file.name.toLowerCase().endsWith(".json")) {
      setKatFile(null);
      setKatFileError("Public KAT 文件必须为 .json 格式");
      return;
    }
    setKatFileError(null);
    setKatFile(file);
    setCheckResult(null);
  };

  const buildDraft = (
    requireRunId: boolean,
  ): {
    budget: BudgetPolicy;
    roundsValue: number | null;
    diffValue: string | null;
    llmConfigJson: string | null;
  } | null => {
    const errors: string[] = [];
    if (!inputFile) {
      errors.push("请上传算法论文 PDF 或密码实现源码文件");
    }
    if (!budget) {
      errors.push("预算预设尚未加载完成");
    }
    if (requireRunId && !RUN_ID_RE.test(runId.trim())) {
      errors.push("run_id 必须匹配 [A-Za-z0-9][A-Za-z0-9_-]{0,63}");
    }

    const parsePositiveInt = (label: string, raw: string, min = 1): number => {
      const value = Number(raw);
      if (!Number.isInteger(value) || value < min) {
        errors.push(`${label}必须为 >= ${min} 的整数`);
        return min;
      }
      return value;
    };

    const parseOptionalIntRange = (
      label: string,
      raw: string,
      min: number,
      max: number,
    ): number | null => {
      const trimmed = raw.trim();
      if (!trimmed) return null;
      const value = Number(trimmed);
      if (!Number.isInteger(value) || value < min || value > max) {
        errors.push(`${label}必须为 ${min}–${max} 之间的整数`);
        return null;
      }
      return value;
    };

    const train = parsePositiveInt("训练样本数", trainSamples);
    const dev = parsePositiveInt("验证样本数", devSamples);
    const test = parsePositiveInt("测试样本数", testSamples);
    const ep = parsePositiveInt("训练 epochs", epochs);

    let roundsValue: number | null = null;
    if (rounds.trim() !== "") {
      const parsed = Number(rounds);
      if (!Number.isInteger(parsed) || parsed < 1) {
        errors.push("目标轮次 --rounds 必须为 >= 1 的整数");
      } else {
        roundsValue = parsed;
      }
    }

    let diffValue: string | null = null;
    if (inputDiff.trim() !== "") {
      const trimmed = inputDiff.trim();
      if (!HEX_RE.test(trimmed)) {
        errors.push("输入差分 --input-diff 必须为十六进制字符串");
      } else {
        diffValue = trimmed;
      }
    }

    const llmOptions: WebLLMOptions = {};
    if (effectiveUsePi && selectedPiModel) {
      llmOptions.provider = selectedPiModel.provider;
    }
    const modelTrimmed = llmModelCustom.trim();
    if (modelTrimmed) {
      llmOptions.model = modelTrimmed;
    } else if (effectiveUsePi && selectedPiModel) {
      llmOptions.model = selectedPiModel.model_id;
    }
    llmOptions.api_type = llmApiType;
    if (thinkingLevel !== "") {
      llmOptions.thinking_level = thinkingLevel;
    }
    const ctxVal = parseOptionalIntRange(
      "上下文窗口 context_window",
      contextWindow,
      4096,
      4_000_000,
    );
    if (ctxVal !== null) {
      llmOptions.context_window = ctxVal;
    }
    const maxTokVal = parseOptionalIntRange(
      "最大输出 max_tokens",
      maxTokens,
      256,
      1_000_000,
    );
    if (maxTokVal !== null) {
      llmOptions.max_tokens = maxTokVal;
    }
    const maxCharsVal = parseOptionalIntRange(
      "文档提取上限 max_source_chars",
      maxSourceChars,
      4000,
      2_000_000,
    );
    if (maxCharsVal !== null) {
      llmOptions.max_source_chars = maxCharsVal;
    }
    if (temperature.trim() !== "") {
      const tempVal = Number(temperature);
      if (!Number.isFinite(tempVal) || tempVal < 0 || tempVal > 2) {
        errors.push("温度 temperature 必须为 0–2 之间的数值");
      } else {
        llmOptions.temperature = tempVal;
      }
    }
    if (timeoutSec.trim() !== "") {
      const toVal = Number(timeoutSec);
      if (!Number.isFinite(toVal) || toVal <= 0 || toVal > 3600) {
        errors.push("超时 timeout_sec 必须为 (0, 3600] 之间的数值");
      } else {
        llmOptions.timeout_sec = toVal;
      }
    }
    const retryVal = parseOptionalIntRange(
      "瞬时重试次数 max_retries",
      maxRetries,
      0,
      10,
    );
    if (retryVal !== null) {
      llmOptions.max_retries = retryVal;
    }

    if (errors.length > 0 || !budget) {
      setFormError(errors.join("；"));
      return null;
    }
    setFormError(null);

    const nextBudget: BudgetPolicy = {
      ...budget,
      train_samples: train,
      dev_samples: dev,
      test_samples: test,
      epochs: ep,
    };
    const llmConfigJson =
      Object.keys(llmOptions).length > 0 ? JSON.stringify(llmOptions) : null;
    return { budget: nextBudget, roundsValue, diffValue, llmConfigJson };
  };

  const handleCheck = async () => {
    setCheckError(null);
    setCheckResult(null);
    const draft = buildDraft(false);
    if (!draft || !inputFile) return;
    setBudget(draft.budget);
    setCheckLoading(true);
    try {
      const result = await postCheck({
        inputFile,
        budgetJson: JSON.stringify(draft.budget),
        usePiDsFlash: effectiveUsePi,
        llmConfigJson: draft.llmConfigJson,
      });
      setCheckResult(result);
    } catch (error) {
      setCheckError(errorMessage(error));
    } finally {
      setCheckLoading(false);
    }
  };

  const handleLaunch = async () => {
    setLaunchError(null);
    const draft = buildDraft(true);
    if (!draft || !inputFile) return;
    setBudget(draft.budget);
    setLaunchLoading(true);
    try {
      const result = await createRun({
        inputFile,
        katFile,
        runId: runId.trim(),
        budgetJson: JSON.stringify(draft.budget),
        rounds: draft.roundsValue,
        inputDiff: draft.diffValue,
        autoApprove: !draft.budget.require_human_approval,
        usePiDsFlash: effectiveUsePi,
        llmConfigJson: draft.llmConfigJson,
      });
      onLaunched(result.run_id);
    } catch (error) {
      setLaunchError(errorMessage(error));
    } finally {
      setLaunchLoading(false);
    }
  };

  return (
    <div className="view">
      <div className="view-header">
        <div>
          <h1 className="view-title">
            <Play size={20} color="#1d4ed8" />
            新建分析任务
          </h1>
          <div className="view-sub">
            上传减轮分组密码论文或源码，预检预算与 SHA-256 指纹后启动 8
            节点自动化分析流水线。
          </div>
        </div>
        {health?.active_run_id ? (
          <div className="notice-box warn">
            <AlertTriangle size={15} className="icon" />
            <span>
              当前已有活跃任务 <code>{health.active_run_id}</code>
              ，单卡服务同时仅允许运行 1 个分析任务。
            </span>
          </div>
        ) : null}
      </div>

      {health && !health.llm_configured && !piAvailable ? (
        <div className="notice-box warn">
          <AlertTriangle size={16} className="icon" />
          <span>
            后端当前未检测到 LLM 配置（<code>CIPHER_AGENT_API_KEY</code>
            ）。可在本机设置 <code>~/.pi/agent/models.json</code> 的{" "}
            <code>providers.subopenai</code> 配置后勾选“使用本机 Pi deepseek-flash
            配置”，否则启动任务将返回 400。
          </span>
        </div>
      ) : null}

      <div className="form-grid">
        {/* Inputs */}
        <section className="card">
          <div className="card-title-row">
            <div>
              <div className="card-title">
                <FileText size={16} className="icon" />
                输入材料
              </div>
              <div className="card-sub">
                论文 PDF 或密码参考实现源码（必填），可附带公开 KAT 向量 JSON。
              </div>
            </div>
          </div>

          <div className="form-stack">
            <div className="field">
              <label className="field-label">
                算法论文 / 源码文件 <span className="req">*</span>
              </label>
              <div
                className={`upload-zone ${dragInput ? "drag" : ""} ${
                  inputFile ? "has-file" : ""
                }`}
                onClick={() => inputRef.current?.click()}
                onDragOver={(event) => {
                  event.preventDefault();
                  setDragInput(true);
                }}
                onDragLeave={() => setDragInput(false)}
                onDrop={(event) => {
                  event.preventDefault();
                  setDragInput(false);
                  const file = event.dataTransfer.files?.[0] ?? null;
                  acceptInputFile(file);
                }}
                role="button"
                tabIndex={0}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    inputRef.current?.click();
                  }
                }}
              >
                <UploadCloud size={22} className="upload-icon" />
                {inputFile ? (
                  <>
                    <div className="upload-filename">{inputFile.name}</div>
                    <div className="upload-sub">
                      {fmtBytes(inputFile.size)} · 点击更换文件
                    </div>
                    <button
                      type="button"
                      className="upload-remove"
                      onClick={(event) => {
                        event.stopPropagation();
                        acceptInputFile(null);
                        if (inputRef.current) inputRef.current.value = "";
                      }}
                    >
                      <X size={12} /> 移除文件
                    </button>
                  </>
                ) : (
                  <>
                    <div className="upload-main">拖拽或点击上传</div>
                    <div className="upload-sub">
                      支持 .pdf / .py / .c / .cpp / .h / .txt / .md
                    </div>
                  </>
                )}
                <input
                  ref={inputRef}
                  type="file"
                  accept={INPUT_SUFFIXES.join(",")}
                  style={{ display: "none" }}
                  onClick={(event) => event.stopPropagation()}
                  onChange={(event) => {
                    acceptInputFile(event.target.files?.[0] ?? null);
                    event.target.value = "";
                  }}
                />
              </div>
              {inputFileError ? (
                <div className="field-error">{inputFileError}</div>
              ) : null}
            </div>

            <div className="field">
              <label className="field-label">
                Public KAT 向量 <span className="opt">可选 · .json</span>
              </label>
              <div
                className={`upload-zone optional ${dragKat ? "drag" : ""} ${
                  katFile ? "has-file" : ""
                }`}
                onClick={() => katRef.current?.click()}
                onDragOver={(event) => {
                  event.preventDefault();
                  setDragKat(true);
                }}
                onDragLeave={() => setDragKat(false)}
                onDrop={(event) => {
                  event.preventDefault();
                  setDragKat(false);
                  const file = event.dataTransfer.files?.[0] ?? null;
                  acceptKatFile(file);
                }}
                role="button"
                tabIndex={0}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    katRef.current?.click();
                  }
                }}
              >
                <UploadCloud size={20} className="upload-icon" />
                {katFile ? (
                  <>
                    <div className="upload-filename">{katFile.name}</div>
                    <div className="upload-sub">
                      {fmtBytes(katFile.size)} · 点击更换文件
                    </div>
                    <button
                      type="button"
                      className="upload-remove"
                      onClick={(event) => {
                        event.stopPropagation();
                        acceptKatFile(null);
                        if (katRef.current) katRef.current.value = "";
                      }}
                    >
                      <X size={12} /> 移除文件
                    </button>
                  </>
                ) : (
                  <>
                    <div className="upload-main">拖拽或点击上传 KAT JSON</div>
                    <div className="upload-sub">
                      包含明文 / 密钥 / 密文向量列表，用于校验抽取实现
                    </div>
                  </>
                )}
                <input
                  ref={katRef}
                  type="file"
                  accept=".json"
                  style={{ display: "none" }}
                  onClick={(event) => event.stopPropagation()}
                  onChange={(event) => {
                    acceptKatFile(event.target.files?.[0] ?? null);
                    event.target.value = "";
                  }}
                />
              </div>
              {katFileError ? (
                <div className="field-error">{katFileError}</div>
              ) : null}
            </div>

            <div className="field">
              <label className="field-label" htmlFor="run-id-input">
                运行标识 run_id <span className="req">*</span>
              </label>
              <div className="link-row">
                <input
                  id="run-id-input"
                  className="input mono"
                  value={runId}
                  onChange={(event) => setRunId(event.target.value)}
                  placeholder="例如 web-20261227-153000-abc"
                  spellCheck={false}
                />
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setRunId(makeDefaultRunId())}
                >
                  重新生成
                </button>
              </div>
              <div className="field-hint">
                需匹配 <code>[A-Za-z0-9][A-Za-z0-9_-]{"{0,63}"}</code>
                ，且不能与历史运行重名（冲突返回 409）。
              </div>
            </div>
          </div>
        </section>

        {/* Budget & parameters */}
        <section className="card">
          <div className="card-title-row">
            <div>
              <div className="card-title">
                <ShieldCheck size={16} className="icon" />
                预算预设与参数
              </div>
              <div className="card-sub">
                预设数值来自后端 <code>/api/v1/presets</code>
                ，可在表单内微调后随请求提交。
              </div>
            </div>
          </div>

          {presetsError ? (
            <div className="error-box">
              <AlertTriangle size={15} className="icon" />
              <span>加载预设失败：{presetsError}</span>
            </div>
          ) : null}

          {budget === null ? (
            <div className="loading-inline">
              <Loader2 size={15} className="spin" /> 正在加载预算预设…
            </div>
          ) : (
            <div className="form-stack">
              <div className="field">
                <label className="field-label">预算预设</label>
                <div className="preset-grid">
                  {presetNames.map((name) => {
                    const preset = presets?.[name];
                    const label = PRESET_LABELS[name] ?? {
                      title: name,
                      desc: preset?.execution_mode ?? "",
                    };
                    return (
                      <button
                        key={name}
                        type="button"
                        className={`preset-card ${presetName === name ? "active" : ""}`}
                        onClick={() => presets && applyPreset(name, presets)}
                      >
                        <div className="preset-head">
                          <span>{label.title}</span>
                          <span className="tag">{name}</span>
                        </div>
                        <div className="preset-meta">
                          {label.desc}
                          <br />
                          mode={preset?.execution_mode ?? "—"} · dev=
                          {preset?.device ?? "—"}
                          <br />
                          epochs={preset?.epochs ?? "—"} · train=
                          {preset?.train_samples ?? "—"}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="input-row">
                <div className="field">
                  <label className="field-label" htmlFor="device-select">
                    设备 device
                  </label>
                  <select
                    id="device-select"
                    className="select mono"
                    value={budget.device}
                    onChange={(event) =>
                      patchBudget({ device: event.target.value })
                    }
                  >
                    <option value="cpu">cpu</option>
                    <option value="cuda:0">cuda:0</option>
                    <option value="cuda">cuda</option>
                  </select>
                </div>
                <div className="field">
                  <label className="field-label" htmlFor="epochs-input">
                    训练 epochs
                  </label>
                  <input
                    id="epochs-input"
                    className="input mono"
                    type="number"
                    min={1}
                    value={epochs}
                    onChange={(event) => setEpochs(event.target.value)}
                  />
                </div>
              </div>

              <div className="input-row">
                <div className="field">
                  <label className="field-label" htmlFor="train-input">
                    训练样本数
                  </label>
                  <input
                    id="train-input"
                    className="input mono"
                    type="number"
                    min={1}
                    value={trainSamples}
                    onChange={(event) => setTrainSamples(event.target.value)}
                  />
                </div>
                <div className="field">
                  <label className="field-label" htmlFor="dev-input">
                    验证样本数
                  </label>
                  <input
                    id="dev-input"
                    className="input mono"
                    type="number"
                    min={1}
                    value={devSamples}
                    onChange={(event) => setDevSamples(event.target.value)}
                  />
                </div>
                <div className="field">
                  <label className="field-label" htmlFor="test-input">
                    测试样本数
                  </label>
                  <input
                    id="test-input"
                    className="input mono"
                    type="number"
                    min={1}
                    value={testSamples}
                    onChange={(event) => setTestSamples(event.target.value)}
                  />
                </div>
              </div>

              <div className="input-row">
                <div className="field">
                  <label className="field-label" htmlFor="rounds-input">
                    目标轮次 <span className="opt">--rounds 可选</span>
                  </label>
                  <input
                    id="rounds-input"
                    className="input mono"
                    type="number"
                    min={1}
                    placeholder="自动检测"
                    value={rounds}
                    onChange={(event) => setRounds(event.target.value)}
                  />
                </div>
                <div className="field">
                  <label className="field-label" htmlFor="diff-input">
                    输入差分 <span className="opt">--input-diff 可选</span>
                  </label>
                  <input
                    id="diff-input"
                    className="input mono"
                    placeholder="例如 0000008080000000"
                    value={inputDiff}
                    onChange={(event) => setInputDiff(event.target.value)}
                    spellCheck={false}
                  />
                </div>
              </div>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={budget.include_mlp_control}
                  onChange={(event) =>
                    patchBudget({ include_mlp_control: event.target.checked })
                  }
                />
                <span>
                  <span className="cb-title">包含 MLP 对照臂</span>
                  <span className="cb-hint" style={{ display: "block" }}>
                    include_mlp_control：在创新 1 中额外训练 MLP
                    对照以比较表示增益是否来自骨干架构。
                  </span>
                </span>
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={budget.require_human_approval}
                  onChange={(event) =>
                    patchBudget({
                      require_human_approval: event.target.checked,
                    })
                  }
                />
                <span>
                  <span className="cb-title">开启双人工门禁审批</span>
                  <span className="cb-hint" style={{ display: "block" }}>
                    require_human_approval：在{" "}
                    <code>approval_extraction</code> 与{" "}
                    <code>approval_training</code>{" "}
                    两个节点暂停等待人工放行（未勾选时自动放行）。
                  </span>
                </span>
              </label>
            </div>
          )}
        </section>
      </div>

      {/* Model, thinking level, context window & runtime config */}
      <section className="card">
        <div className="card-title-row">
          <div>
            <div className="card-title">
              <Cpu size={16} className="icon" />
              模型与推理配置（思考等级 / 上下文窗口 / 输出上限）
            </div>
            <div className="card-sub">
              自动加载本机 Pi <code>models.json</code> 中全部{" "}
              <code>openai-completions</code> 与{" "}
              <code>openai-responses</code>{" "}
              模型，或使用环境变量自定义接口，独立控制思考等级、上下文窗口与重试策略。
            </div>
          </div>
        </div>

        <div className="form-stack">
          <label
            className={`checkbox-row ${piAvailable ? "" : "disabled"}`}
            title={
              piAvailable
                ? "勾选后由后端从 ~/.pi/agent/models.json 注入对应 provider 的密钥与接口地址"
                : "未检测到 ~/.pi/agent/models.json 中的兼容模型配置"
            }
          >
            <input
              type="checkbox"
              disabled={!piAvailable}
              checked={effectiveUsePi}
              onChange={(event) => {
                setUsePiDsFlash(event.target.checked);
                setCheckResult(null);
              }}
            />
            <span>
              <span className="cb-title">使用本机 Pi 模型配置（models.json）</span>
              <span className="cb-hint" style={{ display: "block" }}>
                {piAvailable
                  ? `已发现 ${piModels.length} 个兼容模型；API 密钥仅保留在后端内存，不下发浏览器。`
                  : "当前未检测到本机 Pi 模型配置，将使用 CIPHER_AGENT_API_KEY 环境变量。"}
              </span>
            </span>
          </label>

          <div className="field-row">
            {effectiveUsePi && piModels.length > 0 ? (
              <div className="field">
                <label htmlFor="pi-model-select">Pi 模型目录</label>
                <select
                  id="pi-model-select"
                  className="select"
                  value={selectedPiKey}
                  onChange={(event) => {
                    const found = piModels.find(
                      (m) => piModelKey(m) === event.target.value,
                    );
                    if (found) {
                      applyPiModelSelection(found);
                    }
                  }}
                >
                  {piModelsByProvider.map((group) => (
                    <optgroup
                      key={group.provider}
                      label={`${group.provider}（${group.models.length}）`}
                    >
                      {group.models.map((item) => (
                        <option key={piModelKey(item)} value={piModelKey(item)}>
                          {item.model_id}
                          {item.name && item.name !== item.model_id
                            ? ` · ${item.name}`
                            : ""}{" "}
                          [{item.api === "openai-responses" ? "Responses" : "Completions"} ·{" "}
                          {fmtTokenCount(item.context_window)} /{" "}
                          {fmtTokenCount(item.max_tokens)}]
                        </option>
                      ))}
                    </optgroup>
                  ))}
                </select>
                <span className="field-hint">
                  切换模型后自动填入该模型推荐的协议、上下文窗口与最大输出 token。
                </span>
              </div>
            ) : null}

            <div className="field">
              <label htmlFor="llm-model-input">模型 ID（model）</label>
              <input
                id="llm-model-input"
                type="text"
                className="input mono"
                value={llmModelCustom}
                placeholder={health?.llm_model || "deepseek-flash"}
                onChange={(event) => {
                  setLlmModelCustom(event.target.value);
                  setCheckResult(null);
                }}
              />
              <span className="field-hint">
                留空则沿用所选 Pi 模型或环境变量 <code>CIPHER_AGENT_MODEL</code>。
              </span>
            </div>

            <div className="field">
              <label htmlFor="llm-api-type">接口协议（api_type）</label>
              <select
                id="llm-api-type"
                className="select mono"
                value={llmApiType}
                onChange={(event) => {
                  setLlmApiType(event.target.value as ApiType);
                  setCheckResult(null);
                }}
              >
                <option value="openai-completions">openai-completions (/v1/chat/completions)</option>
                <option value="openai-responses">openai-responses (/v1/responses)</option>
              </select>
              <span className="field-hint">
                选择 Pi 模型时自动同步；<code>sol / astra / luna / terra</code> 等模型使用 Responses 协议。
              </span>
            </div>
          </div>

          <div className="field">
            <label>思考等级（thinking_level → reasoning_effort）</label>
            <div className="seg-group" style={{ flexWrap: "wrap" }}>
              {THINKING_OPTIONS.map((opt) => {
                const supportedList =
                  effectiveUsePi && selectedPiModel
                    ? selectedPiModel.thinking_levels
                    : [];
                const unsupported =
                  opt.value !== "" &&
                  supportedList.length > 0 &&
                  !supportedList.includes(opt.value);
                const mapped =
                  opt.value !== "" && effectiveUsePi && selectedPiModel
                    ? selectedPiModel.thinking_level_map[opt.value]
                    : undefined;
                return (
                  <button
                    key={opt.value || "default"}
                    type="button"
                    className={`seg-btn ${thinkingLevel === opt.value ? "active" : ""}`}
                    disabled={unsupported}
                    title={
                      unsupported
                        ? `当前模型不支持 ${opt.label}（支持：${supportedList.join(", ")}）`
                        : mapped
                          ? `映射为 reasoning_effort=${mapped}`
                          : "使用该思考等级"
                    }
                    onClick={() => {
                      setThinkingLevel(opt.value);
                      setCheckResult(null);
                    }}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
            <span className="field-hint">
              {thinkingLevel === ""
                ? "默认：不显式覆盖思考等级，交由模型服务端默认值处理。快速联调推荐 low 或 off，复杂论文/密码推导推荐 high。"
                : effectiveUsePi &&
                    selectedPiModel &&
                    selectedPiModel.thinking_level_map[thinkingLevel]
                  ? `当前映射：thinking_level=${thinkingLevel} → reasoning_effort=${selectedPiModel.thinking_level_map[thinkingLevel]}`
                  : `当前配置：thinking_level=${thinkingLevel}`}
            </span>
          </div>

          <div className="field-row">
            <div className="field">
              <label htmlFor="llm-context-window">
                上下文窗口（context_window，tokens）
              </label>
              <input
                id="llm-context-window"
                type="number"
                min={4096}
                max={4000000}
                step={1024}
                className="input mono"
                value={contextWindow}
                placeholder="例如 1048576"
                onChange={(event) => {
                  setContextWindow(event.target.value);
                  setCheckResult(null);
                }}
              />
              <div className="seg-group" style={{ marginTop: 6 }}>
                {CONTEXT_WINDOW_PRESETS.map((presetItem) => (
                  <button
                    key={presetItem.label}
                    type="button"
                    className={`seg-btn ${
                      contextWindow === String(presetItem.value) ? "active" : ""
                    }`}
                    onClick={() => {
                      setContextWindow(String(presetItem.value));
                      setCheckResult(null);
                    }}
                  >
                    {presetItem.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="field">
              <label htmlFor="llm-max-tokens">
                最大输出 Token（max_tokens）
              </label>
              <input
                id="llm-max-tokens"
                type="number"
                min={256}
                max={1000000}
                step={256}
                className="input mono"
                value={maxTokens}
                placeholder="例如 32000"
                onChange={(event) => {
                  setMaxTokens(event.target.value);
                  setCheckResult(null);
                }}
              />
              <span className="field-hint">
                留空则沿用所选 Pi 模型上限或服务端默认值。
              </span>
            </div>

            <div className="field">
              <label htmlFor="llm-max-source-chars">
                文档提取字符上限（max_source_chars）
              </label>
              <input
                id="llm-max-source-chars"
                type="number"
                min={4000}
                max={2000000}
                step={4000}
                className="input mono"
                value={maxSourceChars}
                placeholder="留空按上下文窗口自动推导"
                onChange={(event) => {
                  setMaxSourceChars(event.target.value);
                  setCheckResult(null);
                }}
              />
              <span className="field-hint">
                控制长 PDF/源码送入抽取提示词的最大字符数（默认 80K，按窗口自动扩展最高至 400K）。
              </span>
            </div>
          </div>

          <div className="field-row">
            <div className="field">
              <label htmlFor="llm-temperature">采样温度（temperature）</label>
              <input
                id="llm-temperature"
                type="number"
                min={0}
                max={2}
                step={0.1}
                className="input mono"
                value={temperature}
                onChange={(event) => {
                  setTemperature(event.target.value);
                  setCheckResult(null);
                }}
              />
            </div>

            <div className="field">
              <label htmlFor="llm-timeout-sec">单次请求超时（秒）</label>
              <input
                id="llm-timeout-sec"
                type="number"
                min={10}
                max={3600}
                step={10}
                className="input mono"
                value={timeoutSec}
                onChange={(event) => {
                  setTimeoutSec(event.target.value);
                  setCheckResult(null);
                }}
              />
            </div>

            <div className="field">
              <label htmlFor="llm-max-retries">瞬时 5xx 重试次数</label>
              <input
                id="llm-max-retries"
                type="number"
                min={0}
                max={10}
                step={1}
                className="input mono"
                value={maxRetries}
                onChange={(event) => {
                  setMaxRetries(event.target.value);
                  setCheckResult(null);
                }}
              />
            </div>
          </div>
        </div>
      </section>

      {/* Actions & preflight result */}
      <section className="card">
        <div className="card-title-row">
          <div>
            <div className="card-title">
              <ShieldCheck size={16} className="icon" />
              预检与启动
            </div>
            <div className="card-sub">
              预检调用 <code>POST /api/v1/check</code>{" "}
              校验上传文件与预算（零副作用）；启动调用{" "}
              <code>POST /api/v1/runs</code> 拉起独立分析子进程。
            </div>
          </div>
        </div>

        {formError ? (
          <div className="error-box" style={{ marginBottom: 12 }}>
            <AlertTriangle size={15} className="icon" />
            <span>{formError}</span>
          </div>
        ) : null}

        <div className="actions-bar" style={{ marginTop: 0, paddingTop: 0, borderTop: "none" }}>
          <button
            type="button"
            className="btn"
            onClick={handleCheck}
            disabled={checkLoading || launchLoading || budget === null}
          >
            {checkLoading ? (
              <Loader2 size={15} className="spin" />
            ) : (
              <ShieldCheck size={15} />
            )}
            {checkLoading ? "预检中…" : "预检配置（Check）"}
          </button>
          <button
            type="button"
            className="btn btn-primary btn-lg"
            onClick={handleLaunch}
            disabled={launchLoading || checkLoading || budget === null}
          >
            {launchLoading ? (
              <Loader2 size={16} className="spin" />
            ) : (
              <Play size={16} />
            )}
            {launchLoading ? "正在启动…" : "启动自动化分析"}
          </button>
          <span className="field-hint">
            启动成功后自动跳转到该 <code>run_id</code> 的实时监控页。
          </span>
        </div>

        {checkError ? (
          <div className="error-box check-result">
            <AlertTriangle size={15} className="icon" />
            <span>预检失败：{checkError}</span>
          </div>
        ) : null}

        {launchError ? (
          <div className="error-box check-result">
            <AlertTriangle size={15} className="icon" />
            <span>启动失败：{launchError}</span>
          </div>
        ) : null}

        {checkResult ? (
          <div className="check-result">
            <div className="notice-box success" style={{ marginBottom: 10 }}>
              <CheckCircle2 size={15} className="icon" />
              <span>
                预检通过：文件 <code>{checkResult.input_filename}</code>（
                {fmtBytes(checkResult.input_size)}），预算校验{" "}
                {checkResult.budget_valid ? "有效" : "无效"}，执行模式{" "}
                <code>{checkResult.execution_mode}</code>，设备{" "}
                <code>{checkResult.device}</code>。
              </span>
            </div>
            <div className="kv-grid">
              <div className="kv-item">
                <div className="kv-label">输入文件名</div>
                <div className="kv-value mono">{scalarText(checkResult.input_filename)}</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">输入大小</div>
                <div className="kv-value mono">{fmtBytes(checkResult.input_size)}</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">预算校验</div>
                <div className="kv-value">
                  <span className={`tag ${checkResult.budget_valid ? "ok" : "bad"}`}>
                    {checkResult.budget_valid ? "VALID" : "INVALID"}
                  </span>
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">执行模式 / 设备</div>
                <div className="kv-value mono">
                  {checkResult.execution_mode} / {checkResult.device}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">LLM 配置</div>
                <div className="kv-value">
                  <span className={`tag ${checkResult.llm_configured ? "ok" : "warn"}`}>
                    {checkResult.llm_configured
                      ? `已配置 · ${
                          checkResult.llm_provider
                            ? `${checkResult.llm_provider}/`
                            : ""
                        }${checkResult.llm_model}${
                          checkResult.llm_api_type === "openai-responses"
                            ? " (Responses)"
                            : ""
                        }`
                      : "未配置"}
                  </span>
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">思考等级 / 超时 / 重试</div>
                <div className="kv-value mono">
                  {checkResult.llm_thinking_level
                    ? `${checkResult.llm_thinking_level}${
                        checkResult.llm_reasoning_effort &&
                        checkResult.llm_reasoning_effort !==
                          checkResult.llm_thinking_level
                          ? ` (${checkResult.llm_reasoning_effort})`
                          : ""
                      }`
                    : "默认"}{" "}
                  · {checkResult.llm_timeout_sec ?? 240}s · 重试{" "}
                  {checkResult.llm_max_retries ?? 3}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">上下文窗口 / 输出 / 提取上限</div>
                <div className="kv-value mono">
                  {fmtTokenCount(checkResult.llm_context_window)} /{" "}
                  {fmtTokenCount(checkResult.llm_max_tokens)} /{" "}
                  {checkResult.llm_max_source_chars
                    ? `${fmtInt(checkResult.llm_max_source_chars)} chars`
                    : "自动"}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">预算样本 / epochs</div>
                <div className="kv-value mono">
                  {fmtInt(Number(trainSamples))} / {fmtInt(Number(devSamples))} /{" "}
                  {fmtInt(Number(testSamples))} · {epochs} ep
                </div>
              </div>
              <div className="kv-item" style={{ gridColumn: "1 / -1" }}>
                <div className="kv-label">输入 SHA-256</div>
                <div className="kv-value mono break-all">
                  {checkResult.input_sha256}
                </div>
              </div>
            </div>
            <div className="field-hint mt-8">
              <Info size={12} style={{ verticalAlign: "-2px", marginRight: 4 }} />
              预检不创建任何运行目录；KAT 向量可选，若提供将在沙箱核验阶段参与
              PASS/FAIL 判定。
            </div>
          </div>
        ) : null}
      </section>
    </div>
  );
}
