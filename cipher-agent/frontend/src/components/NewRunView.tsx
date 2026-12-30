import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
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
  AnalysisScope,
  BudgetPolicy,
  CheckResponse,
  ExtractorBackend,
  HealthResponse,
} from "../types/api";
import {
  ApiError,
  createRun,
  fetchPresets,
  postCheck,
} from "../api/client";
import { fmtBytes, fmtInt, scalarText } from "../utils/format";
import LlmConfigCard, {
  buildLlmPayloadFromState,
  fmtTokenCount,
  type LlmFormState,
} from "./LlmConfigCard";

interface NewRunViewProps {
  health: HealthResponse | null;
  llmForm: LlmFormState;
  onLlmFormChange: (next: LlmFormState) => void;
  llmExpanded: boolean;
  onToggleLlmExpanded: () => void;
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
  smoke: { title: "快速体验", desc: "轻量预算（1~2 分钟）" },
  screen: { title: "中等筛选", desc: "平衡精度与耗时" },
  formal: { title: "正式实验", desc: "完整高样本预算" },
};

const SCOPE_OPTIONS: ReadonlyArray<{
  key: AnalysisScope;
  title: string;
  desc: string;
}> = [
  {
    key: "both",
    title: "创新 1 + 创新 2",
    desc: "末轮结构表示对比 + 边界逆剥离全流程",
  },
  {
    key: "innovation1",
    title: "仅运行创新 1",
    desc: "识别末轮结构、自动选表示、输出准确率曲线",
  },
  {
    key: "innovation2",
    title: "仅运行创新 2",
    desc: "逐轮前沿扫描、定位近随机轮与逆剥离融合",
  },
];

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

export default function NewRunView({
  health,
  llmForm,
  onLlmFormChange,
  llmExpanded,
  onToggleLlmExpanded,
  onLaunched,
}: NewRunViewProps) {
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

  const [runId, setRunId] = useState<string>(() => makeDefaultRunId());

  const [trainSamples, setTrainSamples] = useState("256");
  const [devSamples, setDevSamples] = useState("64");
  const [testSamples, setTestSamples] = useState("64");
  const [epochs, setEpochs] = useState("2");
  const [rounds, setRounds] = useState("");
  const [inputDiff, setInputDiff] = useState("");
  const [advancedOpen, setAdvancedOpen] = useState(false);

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

  const applyPreset = useCallback(
    (name: string, source: Record<string, BudgetPolicy>) => {
      const raw = source[name];
      if (!raw) return;
      let nextDevice = normalizeDevice(raw.device || "cpu");
      if (health && !health.cuda_available && nextDevice.startsWith("cuda")) {
        nextDevice = "cpu";
      }
      const next: BudgetPolicy = {
        ...raw,
        analysis_scope: budget?.analysis_scope ?? raw.analysis_scope ?? "both",
        device: nextDevice,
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
    [health, budget?.analysis_scope],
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
    usePiDsFlash: boolean;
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

    const { usePiDsFlash, llmConfigJson } = buildLlmPayloadFromState(
      llmForm,
      piModels,
      errors,
    );
    if (requireRunId && llmForm.mode === "custom" && !llmForm.apiKey.trim()) {
      errors.push("自定义模型模式请先在「模型与推理配置」填写 API Key");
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
    return {
      budget: nextBudget,
      roundsValue,
      diffValue,
      usePiDsFlash,
      llmConfigJson,
    };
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
        usePiDsFlash: draft.usePiDsFlash,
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
        usePiDsFlash: draft.usePiDsFlash,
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

        {/* Analysis scope, compute device & budget */}
        <section className="card">
          <div className="card-title-row">
            <div>
              <div className="card-title">
                <ShieldCheck size={16} className="icon" />
                运行范围、设备与预算
              </div>
              <div className="card-sub">
                选择要运行的创新模块与计算设备，详细参数默认折叠。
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
                <label className="field-label">分析模块选择</label>
                <div className="preset-grid">
                  {SCOPE_OPTIONS.map((opt) => {
                    const currentScope = budget.analysis_scope ?? "both";
                    return (
                      <button
                        key={opt.key}
                        type="button"
                        className={`preset-card ${
                          currentScope === opt.key ? "active" : ""
                        }`}
                        onClick={() => patchBudget({ analysis_scope: opt.key })}
                      >
                        <div className="preset-head">
                          <span>{opt.title}</span>
                        </div>
                        <div className="preset-meta">{opt.desc}</div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="compute-banner">
                <div className="compute-banner-info">
                  <div className="compute-banner-title">
                    <Cpu size={14} />
                    <span>本机计算设备</span>
                  </div>
                  <div className="compute-banner-meta mono">
                    CPU: {health?.cpu_name || "已检测"}
                    {health?.cpu_count ? ` (${health.cpu_count} 核)` : ""}
                    {" · "}
                    GPU:{" "}
                    {health?.gpu_hardware_detected
                      ? `${health.gpu_name || "NVIDIA GPU"}${
                          health.gpu_memory_mib
                            ? ` (${health.gpu_memory_mib} MiB)`
                            : ""
                        }`
                      : "未检测到"}
                  </div>
                  {health?.gpu_hardware_detected && !health.cuda_available && (
                    <div className="compute-banner-hint">
                      检测到 NVIDIA GPU，当前为
                      {health.torch_installed ? " CPU 版 PyTorch" : "无 PyTorch 模式"}
                      ；如需启用 GPU 请运行切换脚本（Windows 双击{" "}
                      <code>switch-gpu-cpu.bat</code> / Linux{" "}
                      <code>./start-web.sh --switch-device</code>）。
                    </div>
                  )}
                </div>
                {health?.cuda_available ? (
                  <div className="compute-toggle" role="group" aria-label="选择 GPU 或 CPU">
                    <button
                      type="button"
                      className={`compute-toggle-btn ${
                        budget.device.startsWith("cuda") ? "active" : ""
                      }`}
                      onClick={() => patchBudget({ device: "cuda:0" })}
                    >
                      使用 GPU
                    </button>
                    <button
                      type="button"
                      className={`compute-toggle-btn ${
                        budget.device === "cpu" ? "active" : ""
                      }`}
                      onClick={() => patchBudget({ device: "cpu" })}
                    >
                      仅使用 CPU
                    </button>
                  </div>
                ) : (
                  <span className="tag">仅 CPU</span>
                )}
              </div>

              <div className="field">
                <label className="field-label">预算档位</label>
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
                          epochs={preset?.epochs ?? "—"} · samples=
                          {preset?.train_samples ?? "—"}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="advanced-toggle-row">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setAdvancedOpen((prev) => !prev)}
                >
                  {advancedOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                  {advancedOpen ? "收起高级参数" : "高级参数微调（轮次 / 差分 / 样本 / 门禁）"}
                </button>
                <span className="field-hint mono">
                  extractor={budget.extractor_backend ?? "pi_sdk"} · device=
                  {budget.device} · epochs={epochs} · train={trainSamples}
                  {rounds ? ` · r=${rounds}` : ""}
                </span>
              </div>

              {advancedOpen ? (
                <div className="advanced-panel">
                  <div className="input-row">
                    <div className="field">
                      <label className="field-label" htmlFor="extractor-select">
                        论文提取引擎
                      </label>
                      <select
                        id="extractor-select"
                        className="select"
                        value={budget.extractor_backend ?? "pi_sdk"}
                        onChange={(event) =>
                          patchBudget({
                            extractor_backend: event.target
                              .value as ExtractorBackend,
                          })
                        }
                      >
                        <option value="pi_sdk">
                          Pi Agent SDK（默认 · 多步读页/看图/沙箱调试）
                        </option>
                        <option value="auto">
                          自动（优先 Pi SDK，未就绪时回退 LangChain）
                        </option>
                        <option value="langchain">
                          LangChain 单轮结构化重试
                        </option>
                      </select>
                      <div className="field-hint">
                        {health?.pi_extractor_ready ? (
                          <>
                            Pi SDK 已就绪（Node v
                            {health.pi_extractor_node_version}
                            {health.pdf_image_render_available
                              ? " · 支持 PDF 表格/公式图像识别"
                              : ""}
                            ）
                          </>
                        ) : (
                          <>
                            Pi SDK 未就绪：
                            {health?.pi_extractor_reason ||
                              "请运行 start-web 脚本完成自动安装，或切换为 LangChain"}
                          </>
                        )}
                      </div>
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor="max-tool-calls-input">
                        Pi 提取最大工具步数
                      </label>
                      <input
                        id="max-tool-calls-input"
                        className="input mono"
                        type="number"
                        min={1}
                        max={64}
                        value={budget.max_extractor_tool_calls ?? 16}
                        onChange={(event) => {
                          const parsed = Number.parseInt(event.target.value, 10);
                          if (Number.isFinite(parsed) && parsed >= 1 && parsed <= 64) {
                            patchBudget({ max_extractor_tool_calls: parsed });
                          }
                        }}
                      />
                      <div className="field-hint">
                        限制搜索/读页/看图/沙箱调试与提交的总工具步数（默认 16）
                      </div>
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
                        <option
                          value="cuda:0"
                          disabled={health !== null && !health.cuda_available}
                        >
                          cuda:0
                          {health !== null && !health.cuda_available
                            ? "（当前不可用）"
                            : ""}
                        </option>
                        <option
                          value="cuda"
                          disabled={health !== null && !health.cuda_available}
                        >
                          cuda
                          {health !== null && !health.cuda_available
                            ? "（当前不可用）"
                            : ""}
                        </option>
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
                        placeholder="留空自动探测"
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
                        在创新 1 中额外训练 MLP 对照臂。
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
                        在抽取后与训练前暂停等待人工确认（不勾选则全自动运行）。
                      </span>
                    </span>
                  </label>
                </div>
              ) : null}
            </div>
          )}
        </section>
      </div>

      {/* Compact LLM summary strip + expandable standalone configuration card */}
      <div className="llm-summary-bar">
        <div className="llm-summary-meta">
          <Cpu size={15} color="#1d4ed8" />
          <strong>模型配置</strong>
          <span className="tag">
            {llmForm.mode === "custom"
              ? "自定义接口"
              : llmForm.mode === "pi"
                ? "本机 Pi"
                : "环境变量"}
          </span>
          <span className="mono">{llmForm.model || "未指定模型"}</span>
          {llmForm.mode === "custom" && llmForm.baseUrl.trim() ? (
            <span className="field-hint mono">
              @ {llmForm.baseUrl.replace(/^https?:\/\//, "").split("/")[0]}
            </span>
          ) : null}
          <span className="tag">
            思考：{llmForm.thinkingLevel || "默认"}
          </span>
          <span className="tag">
            窗口：{fmtTokenCount(llmForm.contextWindow ? Number(llmForm.contextWindow) : null)}
          </span>
          {llmForm.mode === "custom" && !llmForm.apiKey.trim() ? (
            <span className="tag warn">待填 API Key</span>
          ) : (
            <span className="tag ok">已就绪</span>
          )}
        </div>
        <button
          type="button"
          className="btn btn-sm"
          onClick={onToggleLlmExpanded}
        >
          {llmExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          {llmExpanded ? "收起模型配置" : "展开编辑 / 拉取模型 / 测试连接"}
        </button>
      </div>

      {llmExpanded ? (
        <LlmConfigCard
          health={health}
          value={llmForm}
          onChange={(next) => {
            onLlmFormChange(next);
            setCheckResult(null);
          }}
        />
      ) : null}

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
                      ? `已配置 · ${checkResult.llm_model}${
                          checkResult.llm_base_url_host
                            ? ` @ ${checkResult.llm_base_url_host}`
                            : ""
                        }${
                          checkResult.llm_api_type === "openai-responses"
                            ? " (Responses)"
                            : ""
                        }`
                      : "未配置（请填写 API Key）"}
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
