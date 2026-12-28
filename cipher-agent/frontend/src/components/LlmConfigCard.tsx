import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Eye,
  EyeOff,
  Loader2,
  PlugZap,
  RefreshCw,
  Save,
  Trash2,
} from "lucide-react";
import type {
  ApiType,
  FetchedModelItem,
  HealthResponse,
  LLMTestResponse,
  PiModelInfo,
  ThinkingLevel,
  WebLLMOptions,
} from "../types/api";
import { ApiError, fetchRemoteLlmModels, testLlmConnection } from "../api/client";

export type LlmSourceMode = "custom" | "env" | "pi";

export interface LlmFormState {
  mode: LlmSourceMode;
  baseUrl: string;
  apiKey: string;
  model: string;
  apiType: ApiType;
  thinkingLevel: "" | ThinkingLevel;
  contextWindow: string;
  maxTokens: string;
  maxSourceChars: string;
  temperature: string;
  timeoutSec: string;
  maxRetries: string;
  selectedPiKey: string;
  rememberApiKey: boolean;
}

interface SavedLlmProfile {
  id: string;
  name: string;
  baseUrl: string;
  apiKey: string;
  model: string;
  apiType: ApiType;
  thinkingLevel: "" | ThinkingLevel;
  contextWindow: string;
  maxTokens: string;
  maxSourceChars: string;
  temperature: string;
  timeoutSec: string;
  maxRetries: string;
}

const STORAGE_STATE_KEY = "cipher_agent.llm_form.v1";
const STORAGE_PROFILES_KEY = "cipher_agent.llm_profiles.v1";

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
  { label: "64K", value: 65536 },
  { label: "128K", value: 131072 },
  { label: "256K", value: 262144 },
  { label: "512K", value: 524288 },
  { label: "1M", value: 1048576 },
];

const QUICK_TEMPLATES: Array<{
  label: string;
  baseUrl: string;
  model: string;
  apiType: ApiType;
  thinkingLevel: "" | ThinkingLevel;
  contextWindow: string;
  maxTokens: string;
}> = [
  {
    label: "DeepSeek 官方",
    baseUrl: "https://api.deepseek.com/v1",
    model: "deepseek-chat",
    apiType: "openai-completions",
    thinkingLevel: "",
    contextWindow: "131072",
    maxTokens: "8192",
  },
  {
    label: "DeepSeek 推理",
    baseUrl: "https://api.deepseek.com/v1",
    model: "deepseek-reasoner",
    apiType: "openai-completions",
    thinkingLevel: "high",
    contextWindow: "131072",
    maxTokens: "32768",
  },
  {
    label: "OpenAI 官方",
    baseUrl: "https://api.openai.com/v1",
    model: "gpt-5.2",
    apiType: "openai-responses",
    thinkingLevel: "medium",
    contextWindow: "272000",
    maxTokens: "32768",
  },
];

export function fmtTokenCount(value: number | null | undefined): string {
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

export function piModelKey(model: PiModelInfo): string {
  return `${model.provider}::${model.model_id}`;
}

export function loadInitialLlmFormState(): LlmFormState {
  const defaults: LlmFormState = {
    mode: "custom",
    baseUrl: "https://api.deepseek.com/v1",
    apiKey: "",
    model: "deepseek-chat",
    apiType: "openai-completions",
    thinkingLevel: "",
    contextWindow: "131072",
    maxTokens: "16384",
    maxSourceChars: "",
    temperature: "0",
    timeoutSec: "240",
    maxRetries: "3",
    selectedPiKey: "",
    rememberApiKey: true,
  };
  try {
    const raw = window.localStorage.getItem(STORAGE_STATE_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw) as Partial<LlmFormState>;
    if (!parsed || typeof parsed !== "object") return defaults;
    const mode: LlmSourceMode =
      parsed.mode === "custom" || parsed.mode === "env" || parsed.mode === "pi"
        ? parsed.mode
        : "custom";
    const apiType: ApiType =
      parsed.apiType === "openai-responses"
        ? "openai-responses"
        : "openai-completions";
    return {
      ...defaults,
      ...parsed,
      mode,
      apiType,
      rememberApiKey: parsed.rememberApiKey !== false,
    };
  } catch {
    return defaults;
  }
}

function loadSavedProfiles(): SavedLlmProfile[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_PROFILES_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is SavedLlmProfile =>
        Boolean(item) &&
        typeof item === "object" &&
        typeof (item as SavedLlmProfile).id === "string" &&
        typeof (item as SavedLlmProfile).name === "string",
    );
  } catch {
    return [];
  }
}

export function buildLlmPayloadFromState(
  state: LlmFormState,
  piModels: PiModelInfo[],
  errors: string[],
): { usePiDsFlash: boolean; llmOptions: WebLLMOptions; llmConfigJson: string | null } {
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

  const selectedPi =
    piModels.find((m) => piModelKey(m) === state.selectedPiKey) ??
    piModels[0] ??
    null;

  const opts: WebLLMOptions = {};
  const usePiDsFlash = state.mode === "pi";

  if (state.mode === "custom") {
    const baseUrlTrimmed = state.baseUrl.trim();
    if (baseUrlTrimmed) {
      if (!/^https?:\/\/\S+/.test(baseUrlTrimmed)) {
        errors.push("接口地址 Base URL 必须以 http:// 或 https:// 开头");
      } else {
        opts.base_url = baseUrlTrimmed;
      }
    }
    const keyTrimmed = state.apiKey.trim();
    if (keyTrimmed) {
      opts.api_key = keyTrimmed;
    }
  } else if (state.mode === "pi" && selectedPi) {
    opts.provider = selectedPi.provider;
  }

  const modelTrimmed = state.model.trim();
  if (modelTrimmed) {
    opts.model = modelTrimmed;
  } else if (state.mode === "pi" && selectedPi) {
    opts.model = selectedPi.model_id;
  }

  opts.api_type = state.apiType;

  if (state.thinkingLevel !== "") {
    opts.thinking_level = state.thinkingLevel;
  }

  const ctxVal = parseOptionalIntRange(
    "上下文窗口 context_window",
    state.contextWindow,
    4096,
    4_000_000,
  );
  if (ctxVal !== null) opts.context_window = ctxVal;

  const maxTokVal = parseOptionalIntRange(
    "最大输出 max_tokens",
    state.maxTokens,
    256,
    1_000_000,
  );
  if (maxTokVal !== null) opts.max_tokens = maxTokVal;

  const maxCharsVal = parseOptionalIntRange(
    "文档提取上限 max_source_chars",
    state.maxSourceChars,
    4000,
    2_000_000,
  );
  if (maxCharsVal !== null) opts.max_source_chars = maxCharsVal;

  if (state.temperature.trim() !== "") {
    const tempVal = Number(state.temperature);
    if (!Number.isFinite(tempVal) || tempVal < 0 || tempVal > 2) {
      errors.push("采样温度 temperature 必须为 0–2 之间的数值");
    } else {
      opts.temperature = tempVal;
    }
  }

  if (state.timeoutSec.trim() !== "") {
    const toVal = Number(state.timeoutSec);
    if (!Number.isFinite(toVal) || toVal <= 0 || toVal > 3600) {
      errors.push("请求超时 timeout_sec 必须为 (0, 3600] 之间的数值");
    } else {
      opts.timeout_sec = toVal;
    }
  }

  const retryVal = parseOptionalIntRange(
    "瞬时重试次数 max_retries",
    state.maxRetries,
    0,
    10,
  );
  if (retryVal !== null) opts.max_retries = retryVal;

  const llmConfigJson =
    Object.keys(opts).length > 0 ? JSON.stringify(opts) : null;
  return { usePiDsFlash, llmOptions: opts, llmConfigJson };
}

interface LlmConfigCardProps {
  health: HealthResponse | null;
  value: LlmFormState;
  onChange: (next: LlmFormState) => void;
}

export default function LlmConfigCard({
  health,
  value,
  onChange,
}: LlmConfigCardProps) {
  const [showKey, setShowKey] = useState(false);
  const [profiles, setProfiles] = useState<SavedLlmProfile[]>(() =>
    loadSavedProfiles(),
  );
  const [activeProfileId, setActiveProfileId] = useState<string>("");
  const [profileName, setProfileName] = useState<string>("");
  const [profileMsg, setProfileMsg] = useState<string | null>(null);

  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<LLMTestResponse | null>(null);
  const [testError, setTestError] = useState<string | null>(null);

  const [fetchingModels, setFetchingModels] = useState(false);
  const [fetchedModels, setFetchedModels] = useState<FetchedModelItem[]>([]);
  const [fetchedHost, setFetchedHost] = useState<string | null>(null);
  const [modelFilter, setModelFilter] = useState<string>("");
  const [fetchModelsMsg, setFetchModelsMsg] = useState<string | null>(null);
  const [fetchModelsError, setFetchModelsError] = useState<string | null>(null);
  const lastAutoFetchSigRef = useRef<string>("");
  const piInitRef = useRef(false);

  const piModels = useMemo(() => health?.pi_models ?? [], [health]);
  const piAvailable =
    health?.pi_ds_flash_configured === true || piModels.length > 0;

  const selectedPiModel = useMemo(
    () => piModels.find((item) => piModelKey(item) === value.selectedPiKey) ?? null,
    [piModels, value.selectedPiKey],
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

  // Persist current form state to localStorage (omitting apiKey if rememberApiKey is off).
  useEffect(() => {
    try {
      const toStore: LlmFormState = value.rememberApiKey
        ? value
        : { ...value, apiKey: "" };
      window.localStorage.setItem(STORAGE_STATE_KEY, JSON.stringify(toStore));
    } catch {
      // Ignore storage quota/privacy mode errors.
    }
  }, [value]);

  // Ensure a valid selectedPiKey exists if user switches to Pi mode.
  useEffect(() => {
    if (piInitRef.current || piModels.length === 0 || value.selectedPiKey) return;
    piInitRef.current = true;
    const preferred =
      piModels.find(
        (m) => m.provider === "subopenai" && m.model_id === "deepseek-flash",
      ) ?? piModels[0];
    if (preferred) {
      onChange({ ...value, selectedPiKey: piModelKey(preferred) });
    }
  }, [piModels, value, onChange]);

  const patch = useCallback(
    (delta: Partial<LlmFormState>) => {
      onChange({ ...value, ...delta });
      setTestResult(null);
      setTestError(null);
    },
    [value, onChange],
  );

  const applyPiModel = useCallback(
    (model: PiModelInfo) => {
      const nextThinking =
        value.thinkingLevel !== "" &&
        model.thinking_levels.length > 0 &&
        !model.thinking_levels.includes(value.thinkingLevel)
          ? ""
          : value.thinkingLevel;
      patch({
        mode: "pi",
        selectedPiKey: piModelKey(model),
        model: model.model_id,
        apiType: model.api ?? "openai-completions",
        contextWindow:
          model.context_window !== null ? String(model.context_window) : "",
        maxTokens: model.max_tokens !== null ? String(model.max_tokens) : "",
        thinkingLevel: nextThinking,
      });
    },
    [patch, value.thinkingLevel],
  );

  const persistProfiles = (next: SavedLlmProfile[]) => {
    setProfiles(next);
    try {
      window.localStorage.setItem(STORAGE_PROFILES_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage failures.
    }
  };

  const handleSaveProfile = () => {
    const cleanName =
      profileName.trim() ||
      `${value.model.trim() || "自定义模型"} (${
        value.baseUrl.replace(/^https?:\/\//, "").split("/")[0] || "custom"
      })`;
    const existing = profiles.find((p) => p.name === cleanName);
    const id = existing ? existing.id : `prof-${Date.now().toString(36)}`;
    const entry: SavedLlmProfile = {
      id,
      name: cleanName,
      baseUrl: value.baseUrl.trim(),
      apiKey: value.rememberApiKey ? value.apiKey.trim() : "",
      model: value.model.trim(),
      apiType: value.apiType,
      thinkingLevel: value.thinkingLevel,
      contextWindow: value.contextWindow.trim(),
      maxTokens: value.maxTokens.trim(),
      maxSourceChars: value.maxSourceChars.trim(),
      temperature: value.temperature.trim(),
      timeoutSec: value.timeoutSec.trim(),
      maxRetries: value.maxRetries.trim(),
    };
    const next = existing
      ? profiles.map((p) => (p.id === id ? entry : p))
      : [...profiles, entry];
    persistProfiles(next);
    setActiveProfileId(id);
    setProfileName(cleanName);
    setProfileMsg(`已保存方案「${cleanName}」到本机浏览器`);
  };

  const handleApplyProfile = (profile: SavedLlmProfile) => {
    setActiveProfileId(profile.id);
    setProfileName(profile.name);
    setProfileMsg(null);
    patch({
      mode: "custom",
      baseUrl: profile.baseUrl,
      apiKey: profile.apiKey || value.apiKey,
      model: profile.model,
      apiType: profile.apiType,
      thinkingLevel: profile.thinkingLevel,
      contextWindow: profile.contextWindow,
      maxTokens: profile.maxTokens,
      maxSourceChars: profile.maxSourceChars,
      temperature: profile.temperature,
      timeoutSec: profile.timeoutSec,
      maxRetries: profile.maxRetries,
    });
  };

  const handleDeleteProfile = (id: string) => {
    const next = profiles.filter((p) => p.id !== id);
    persistProfiles(next);
    if (activeProfileId === id) {
      setActiveProfileId("");
    }
    setProfileMsg("已删除该方案");
  };

  const filteredFetchedModels = useMemo(() => {
    const q = modelFilter.trim().toLowerCase();
    if (!q) return fetchedModels;
    return fetchedModels.filter(
      (item) =>
        item.id.toLowerCase().includes(q) ||
        (item.display_name?.toLowerCase().includes(q) ?? false) ||
        (item.owned_by?.toLowerCase().includes(q) ?? false),
    );
  }, [fetchedModels, modelFilter]);

  const applyFetchedModel = useCallback(
    (item: FetchedModelItem) => {
      const nextPatch: Partial<LlmFormState> = { model: item.id };
      if (item.context_window !== null) {
        nextPatch.contextWindow = String(item.context_window);
      }
      if (item.max_tokens !== null) {
        nextPatch.maxTokens = String(item.max_tokens);
      }
      patch(nextPatch);
    },
    [patch],
  );

  const handleFetchModels = useCallback(
    async (opts?: { silentIfEmpty?: boolean }) => {
      const isCustom = value.mode === "custom";
      const baseUrl = isCustom ? value.baseUrl.trim() : "";
      const apiKey = isCustom ? value.apiKey.trim() : "";

      if (isCustom && !/^https?:\/\/\S+/.test(baseUrl)) {
        if (!opts?.silentIfEmpty) {
          setFetchModelsError("请先填写有效的 http:// 或 https:// 接口地址 Base URL");
        }
        return;
      }

      setFetchModelsError(null);
      setFetchModelsMsg(null);
      setFetchingModels(true);
      try {
        const resp = await fetchRemoteLlmModels({
          base_url: isCustom ? baseUrl : null,
          api_key: isCustom ? apiKey || null : null,
          use_env_fallback: value.mode === "env",
        });
        if (!resp.ok) {
          setFetchModelsError(resp.error || "获取模型列表失败");
          return;
        }
        setFetchedModels(resp.models);
        setFetchedHost(resp.base_url_host);
        setModelFilter("");
        if (resp.models.length === 0) {
          setFetchModelsMsg(
            `已连接 ${resp.base_url_host ?? "接口"}（${resp.latency_ms} ms），但 /models 返回空列表，可手动输入模型 ID`,
          );
          return;
        }
        const currentModel = value.model.trim();
        const hasCurrent = resp.models.some((m) => m.id === currentModel);
        if (!currentModel || !hasCurrent) {
          const picked =
            resp.models.find((m) => /deepseek/i.test(m.id)) ??
            resp.models.find((m) => /gpt|claude|gemini/i.test(m.id)) ??
            resp.models[0];
          const nextPatch: Partial<LlmFormState> = { model: picked.id };
          if (picked.context_window !== null) {
            nextPatch.contextWindow = String(picked.context_window);
          }
          if (picked.max_tokens !== null) {
            nextPatch.maxTokens = String(picked.max_tokens);
          }
          onChange({ ...value, ...nextPatch });
          setFetchModelsMsg(
            `已自动获取 ${resp.models.length} 个模型（${resp.latency_ms} ms），并自动填入 ${picked.id}`,
          );
        } else {
          setFetchModelsMsg(
            `已获取 ${resp.models.length} 个模型（${resp.latency_ms} ms），当前模型 ${currentModel} 在可用列表中`,
          );
        }
      } catch (error) {
        const msg =
          error instanceof ApiError
            ? error.message
            : error instanceof Error
              ? error.message
              : String(error);
        setFetchModelsError(msg);
      } finally {
        setFetchingModels(false);
      }
    },
    [value, onChange],
  );

  const maybeAutoFetchOnBlur = useCallback(() => {
    if (value.mode !== "custom") return;
    const baseUrl = value.baseUrl.trim();
    const apiKey = value.apiKey.trim();
    if (!/^https?:\/\/[^/\s]+/.test(baseUrl) || !apiKey) return;
    const sig = `${baseUrl}::${apiKey.length}:${apiKey.slice(0, 4)}:${apiKey.slice(-4)}`;
    if (lastAutoFetchSigRef.current === sig) return;
    lastAutoFetchSigRef.current = sig;
    void handleFetchModels({ silentIfEmpty: true });
  }, [value.mode, value.baseUrl, value.apiKey, handleFetchModels]);

  const handleTestConnection = async () => {
    setTestResult(null);
    setTestError(null);
    const errs: string[] = [];
    const { usePiDsFlash, llmOptions } = buildLlmPayloadFromState(
      value,
      piModels,
      errs,
    );
    if (value.mode === "custom" && !value.apiKey.trim()) {
      errs.push("自定义模式请先填写 API Key");
    }
    if (errs.length > 0) {
      setTestError(errs.join("；"));
      return;
    }
    setTesting(true);
    try {
      const resp = await testLlmConnection({
        use_pi_ds_flash: usePiDsFlash,
        llm_config: llmOptions,
      });
      setTestResult(resp);
    } catch (error) {
      const msg =
        error instanceof ApiError
          ? error.message
          : error instanceof Error
            ? error.message
            : String(error);
      setTestError(msg);
    } finally {
      setTesting(false);
    }
  };

  return (
    <section className="card">
      <div className="card-title-row">
        <div>
          <div className="card-title">
            <Cpu size={16} className="icon" />
            模型与推理配置（独立配置，不依赖 Pi）
          </div>
          <div className="card-sub">
            直接填写你的 OpenAI 兼容接口地址、API Key、模型 ID、思考等级与上下文窗口；配置仅保存在本机浏览器与本次分析子进程内存中，不写入运行产物。
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          {value.mode !== "pi" ? (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void handleFetchModels()}
              disabled={fetchingModels}
            >
              {fetchingModels ? (
                <Loader2 size={14} className="spin" />
              ) : (
                <RefreshCw size={14} />
              )}
              {fetchingModels ? "获取模型中…" : "自动获取模型"}
            </button>
          ) : null}
          <button
            type="button"
            className="btn btn-sm"
            onClick={handleTestConnection}
            disabled={testing}
          >
            {testing ? (
              <Loader2 size={14} className="spin" />
            ) : (
              <PlugZap size={14} />
            )}
            {testing ? "测试连接中…" : "测试接口连接"}
          </button>
        </div>
      </div>

      <div className="form-stack">
        {/* Source mode selector */}
        <div className="field">
          <span className="field-label">配置来源</span>
          <div className="seg-group">
            <button
              type="button"
              className={`seg-btn ${value.mode === "custom" ? "active" : ""}`}
              onClick={() => patch({ mode: "custom" })}
            >
              自定义配置（推荐，不用 Pi）
            </button>
            <button
              type="button"
              className={`seg-btn ${value.mode === "env" ? "active" : ""}`}
              onClick={() => patch({ mode: "env" })}
            >
              环境变量
              {health?.env_llm_configured ? " · 已配置" : ""}
            </button>
            <button
              type="button"
              className={`seg-btn ${value.mode === "pi" ? "active" : ""}`}
              disabled={!piAvailable}
              title={
                piAvailable
                  ? `本机 ~/.pi/agent/models.json（${piModels.length} 个模型）`
                  : "未检测到本机 Pi 配置文件"
              }
              onClick={() => {
                if (selectedPiModel) {
                  applyPiModel(selectedPiModel);
                } else if (piModels.length > 0) {
                  applyPiModel(piModels[0]);
                } else {
                  patch({ mode: "pi" });
                }
              }}
            >
              本机 Pi 配置（可选）
            </button>
          </div>
        </div>

        {/* Custom mode: profiles & quick templates + Base URL & API Key */}
        {value.mode === "custom" ? (
          <>
            <div className="profile-bar">
              <span className="field-label" style={{ margin: 0 }}>
                常用模板：
              </span>
              {QUICK_TEMPLATES.map((tpl) => (
                <button
                  key={tpl.label}
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setActiveProfileId("");
                    setProfileMsg(`已套用「${tpl.label}」模板（请核对或填入 API Key）`);
                    patch({
                      baseUrl: tpl.baseUrl,
                      model: tpl.model,
                      apiType: tpl.apiType,
                      thinkingLevel: tpl.thinkingLevel,
                      contextWindow: tpl.contextWindow,
                      maxTokens: tpl.maxTokens,
                    });
                  }}
                >
                  {tpl.label}
                </button>
              ))}
            </div>

            {profiles.length > 0 ? (
              <div className="profile-bar">
                <span className="field-label" style={{ margin: 0 }}>
                  我的已保存方案：
                </span>
                {profiles.map((prof) => (
                  <span
                    key={prof.id}
                    className={`profile-chip ${
                      activeProfileId === prof.id ? "active" : ""
                    }`}
                    onClick={() => handleApplyProfile(prof)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        handleApplyProfile(prof);
                      }
                    }}
                  >
                    <span>
                      {prof.name} · <span className="mono">{prof.model}</span>
                    </span>
                    <button
                      type="button"
                      className="profile-chip-del"
                      title="删除方案"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleDeleteProfile(prof.id);
                      }}
                    >
                      <Trash2 size={12} />
                    </button>
                  </span>
                ))}
              </div>
            ) : null}

            <div className="input-row">
              <div className="field">
                <label className="field-label" htmlFor="llm-base-url">
                  接口地址 Base URL <span className="req">*</span>
                </label>
                <input
                  id="llm-base-url"
                  type="text"
                  className="input mono"
                  value={value.baseUrl}
                  placeholder="https://api.deepseek.com/v1"
                  onChange={(e) => patch({ baseUrl: e.target.value })}
                  onBlur={maybeAutoFetchOnBlur}
                />
                <span className="field-hint">
                  填完地址与 Key 离开输入框会自动拉取 <code>/models</code> 并填入模型，也可随时点击右上角「自动获取模型」。
                </span>
              </div>

              <div className="field">
                <label className="field-label" htmlFor="llm-api-key">
                  API Key <span className="req">*</span>
                </label>
                <div className="secret-input-wrap">
                  <input
                    id="llm-api-key"
                    type={showKey ? "text" : "password"}
                    className="input mono"
                    autoComplete="off"
                    value={value.apiKey}
                    placeholder="sk-..."
                    onChange={(e) => patch({ apiKey: e.target.value })}
                    onBlur={maybeAutoFetchOnBlur}
                  />
                  <button
                    type="button"
                    className="btn btn-sm"
                    title={showKey ? "隐藏 API Key" : "显示 API Key"}
                    onClick={() => setShowKey((prev) => !prev)}
                  >
                    {showKey ? <EyeOff size={14} /> : <Eye size={14} />}
                  </button>
                </div>
                <span className="field-hint">
                  后端收到后立即纳入内存脱敏表，仅注入本次分析子进程环境变量，不落盘、不回显。
                </span>
              </div>
            </div>
          </>
        ) : null}

        {/* Pi mode optional selector */}
        {value.mode === "pi" && piModels.length > 0 ? (
          <div className="field">
            <label className="field-label" htmlFor="pi-model-select">
              Pi 模型目录（~/.pi/agent/models.json）
            </label>
            <select
              id="pi-model-select"
              className="select"
              value={value.selectedPiKey}
              onChange={(event) => {
                const found = piModels.find(
                  (m) => piModelKey(m) === event.target.value,
                );
                if (found) applyPiModel(found);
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
                      [
                      {item.api === "openai-responses"
                        ? "Responses"
                        : "Completions"}{" "}
                      · {fmtTokenCount(item.context_window)} /{" "}
                      {fmtTokenCount(item.max_tokens)}]
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </div>
        ) : null}

        {value.mode === "env" ? (
          <div className="notice-box">
            <span>
              当前将使用宿主机环境变量{" "}
              <code>CIPHER_AGENT_API_KEY</code> /{" "}
              <code>CIPHER_AGENT_BASE_URL</code>
              {health?.env_llm_configured
                ? `（已检测到环境变量，默认模型 ${health.llm_model}）`
                : "（当前未检测到 CIPHER_AGENT_API_KEY，建议切换到「自定义配置」直接填写）"}
              。
            </span>
          </div>
        ) : null}

        {/* Fetched remote models selector (auto-populated from /models) */}
        {value.mode !== "pi" &&
        (fetchedModels.length > 0 || fetchModelsMsg || fetchModelsError) ? (
          <div className="field">
            {fetchModelsError ? (
              <div className="error-box">
                <AlertTriangle size={14} className="icon" />
                <span>获取模型列表失败：{fetchModelsError}</span>
              </div>
            ) : null}
            {fetchModelsMsg ? (
              <div className="notice-box success" style={{ marginBottom: fetchedModels.length > 0 ? 8 : 0 }}>
                <CheckCircle2 size={14} className="icon" />
                <span>{fetchModelsMsg}</span>
              </div>
            ) : null}
            {fetchedModels.length > 0 ? (
              <div className="input-row">
                {fetchedModels.length > 10 ? (
                  <div className="field" style={{ maxWidth: 220 }}>
                    <label className="field-label" htmlFor="fetched-model-filter">
                      筛选模型（{filteredFetchedModels.length}/{fetchedModels.length}）
                    </label>
                    <input
                      id="fetched-model-filter"
                      type="text"
                      className="input mono"
                      value={modelFilter}
                      placeholder="输入关键词筛选…"
                      onChange={(e) => setModelFilter(e.target.value)}
                    />
                  </div>
                ) : null}
                <div className="field">
                  <label className="field-label" htmlFor="fetched-model-select">
                    已获取模型列表
                    {fetchedHost ? `（${fetchedHost}）` : ""}
                  </label>
                  <select
                    id="fetched-model-select"
                    className="select mono"
                    value={
                      filteredFetchedModels.some((m) => m.id === value.model)
                        ? value.model
                        : ""
                    }
                    onChange={(e) => {
                      const found = fetchedModels.find(
                        (m) => m.id === e.target.value,
                      );
                      if (found) applyFetchedModel(found);
                    }}
                  >
                    {!filteredFetchedModels.some((m) => m.id === value.model) ? (
                      <option value="">
                        — 选择模型自动填入下方（共 {filteredFetchedModels.length} 项）—
                      </option>
                    ) : null}
                    {filteredFetchedModels.map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.id}
                        {item.display_name ? ` · ${item.display_name}` : ""}
                        {item.context_window
                          ? ` [窗口 ${fmtTokenCount(item.context_window)}${
                              item.max_tokens
                                ? ` / 输出 ${fmtTokenCount(item.max_tokens)}`
                                : ""
                            }]`
                          : ""}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            ) : null}
          </div>
        ) : null}

        {/* Model ID & API protocol */}
        <div className="input-row">
          <div className="field">
            <label className="field-label" htmlFor="llm-model-input">
              模型 ID（model）<span className="req">*</span>
            </label>
            <input
              id="llm-model-input"
              type="text"
              className="input mono"
              value={value.model}
              placeholder="例如 deepseek-chat / deepseek-flash / gpt-5.2"
              onChange={(e) => patch({ model: e.target.value })}
            />
            <span className="field-hint">
              可自由填写任意接口支持的模型名称。
            </span>
          </div>

          <div className="field">
            <label className="field-label" htmlFor="llm-api-type">
              接口协议（api_type）
            </label>
            <select
              id="llm-api-type"
              className="select mono"
              value={value.apiType}
              onChange={(e) => patch({ apiType: e.target.value as ApiType })}
            >
              <option value="openai-completions">
                openai-completions (/v1/chat/completions)
              </option>
              <option value="openai-responses">
                openai-responses (/v1/responses)
              </option>
            </select>
            <span className="field-hint">
              DeepSeek / GLM / 大多数中转选 <code>openai-completions</code>；OpenAI
              Responses 模型选 <code>openai-responses</code>。
            </span>
          </div>
        </div>

        {/* Thinking level */}
        <div className="field">
          <span className="field-label">
            思考等级（thinking_level → reasoning_effort）
          </span>
          <div className="seg-group">
            {THINKING_OPTIONS.map((opt) => {
              const supportedList =
                value.mode === "pi" && selectedPiModel
                  ? selectedPiModel.thinking_levels
                  : [];
              const unsupported =
                opt.value !== "" &&
                supportedList.length > 0 &&
                !supportedList.includes(opt.value);
              return (
                <button
                  key={opt.value || "default"}
                  type="button"
                  className={`seg-btn ${
                    value.thinkingLevel === opt.value ? "active" : ""
                  }`}
                  disabled={unsupported}
                  title={
                    unsupported
                      ? `当前 Pi 模型不支持 ${opt.label}`
                      : `设置思考等级为 ${opt.label}`
                  }
                  onClick={() => patch({ thinkingLevel: opt.value })}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
          <span className="field-hint">
            「默认」不传 <code>reasoning_effort</code>，避免不支持该参数的模型报错；推理模型快速联调推荐{" "}
            <code>low</code> 或 <code>off</code>，复杂论文提取推荐{" "}
            <code>medium</code> / <code>high</code>。
          </span>
        </div>

        {/* Context window, max_tokens, max_source_chars */}
        <div className="input-row">
          <div className="field">
            <label className="field-label" htmlFor="llm-context-window">
              上下文窗口（tokens）
            </label>
            <input
              id="llm-context-window"
              type="number"
              min={4096}
              max={4000000}
              step={1024}
              className="input mono"
              value={value.contextWindow}
              placeholder="例如 131072 / 1048576"
              onChange={(e) => patch({ contextWindow: e.target.value })}
            />
            <div className="seg-group" style={{ marginTop: 6 }}>
              {CONTEXT_WINDOW_PRESETS.map((presetItem) => (
                <button
                  key={presetItem.label}
                  type="button"
                  className={`seg-btn ${
                    value.contextWindow === String(presetItem.value)
                      ? "active"
                      : ""
                  }`}
                  onClick={() =>
                    patch({ contextWindow: String(presetItem.value) })
                  }
                >
                  {presetItem.label}
                </button>
              ))}
            </div>
          </div>

          <div className="field">
            <label className="field-label" htmlFor="llm-max-tokens">
              最大输出 Token（max_tokens）
            </label>
            <input
              id="llm-max-tokens"
              type="number"
              min={256}
              max={1000000}
              step={256}
              className="input mono"
              value={value.maxTokens}
              placeholder="留空用服务端默认"
              onChange={(e) => patch({ maxTokens: e.target.value })}
            />
            <span className="field-hint">
              控制单次结构化输出最大长度（密码代码生成建议 ≥ 8192）。
            </span>
          </div>

          <div className="field">
            <label className="field-label" htmlFor="llm-max-source-chars">
              文档提取字符上限 <span className="opt">可选</span>
            </label>
            <input
              id="llm-max-source-chars"
              type="number"
              min={4000}
              max={2000000}
              step={4000}
              className="input mono"
              value={value.maxSourceChars}
              placeholder="留空按窗口自动推导"
              onChange={(e) => patch({ maxSourceChars: e.target.value })}
            />
            <span className="field-hint">
              默认按上下文窗口自动推导（上限 400,000 字符），长 PDF 可手动调整。
            </span>
          </div>
        </div>

        {/* Temperature, timeout, retries */}
        <div className="input-row">
          <div className="field">
            <label className="field-label" htmlFor="llm-temperature">
              采样温度（temperature）
            </label>
            <input
              id="llm-temperature"
              type="number"
              min={0}
              max={2}
              step={0.1}
              className="input mono"
              value={value.temperature}
              onChange={(e) => patch({ temperature: e.target.value })}
            />
          </div>

          <div className="field">
            <label className="field-label" htmlFor="llm-timeout-sec">
              单次请求超时（秒）
            </label>
            <input
              id="llm-timeout-sec"
              type="number"
              min={10}
              max={3600}
              step={10}
              className="input mono"
              value={value.timeoutSec}
              onChange={(e) => patch({ timeoutSec: e.target.value })}
            />
          </div>

          <div className="field">
            <label className="field-label" htmlFor="llm-max-retries">
              瞬时 5xx 重试次数
            </label>
            <input
              id="llm-max-retries"
              type="number"
              min={0}
              max={10}
              step={1}
              className="input mono"
              value={value.maxRetries}
              onChange={(e) => patch({ maxRetries: e.target.value })}
            />
          </div>
        </div>

        {/* Save profile row for custom mode */}
        {value.mode === "custom" ? (
          <div className="profile-bar">
            <input
              type="text"
              className="input"
              style={{ maxWidth: 240 }}
              value={profileName}
              placeholder="方案名称（如：我的 DeepSeek）"
              onChange={(e) => setProfileName(e.target.value)}
            />
            <button
              type="button"
              className="btn btn-sm"
              onClick={handleSaveProfile}
            >
              <Save size={14} />
              保存为常用方案
            </button>
            <label
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 6,
                fontSize: 12.5,
                cursor: "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={value.rememberApiKey}
                onChange={(e) =>
                  patch({ rememberApiKey: e.target.checked })
                }
              />
              记住 API Key（仅存本机浏览器）
            </label>
            {profileMsg ? (
              <span className="field-hint" style={{ color: "var(--primary)" }}>
                {profileMsg}
              </span>
            ) : null}
          </div>
        ) : null}

        {/* Connectivity test result */}
        {testError ? (
          <div className="error-box">
            <AlertTriangle size={15} className="icon" />
            <span>连接测试失败：{testError}</span>
          </div>
        ) : null}

        {testResult ? (
          testResult.ok ? (
            <div className="notice-box success">
              <CheckCircle2 size={15} className="icon" />
              <span>
                接口连接成功（{testResult.latency_ms} ms）：模型{" "}
                <code>{testResult.model}</code>（{testResult.api_type}
                {testResult.base_url_host
                  ? ` · ${testResult.base_url_host}`
                  : ""}
                {testResult.reasoning_effort
                  ? ` · thinking=${testResult.reasoning_effort}`
                  : ""}
                ），回复预览：<code>{testResult.reply_preview || "OK"}</code>
              </span>
            </div>
          ) : (
            <div className="error-box">
              <AlertTriangle size={15} className="icon" />
              <span>
                接口连接失败（{testResult.latency_ms} ms）：
                {testResult.error || "未知错误"}
              </span>
            </div>
          )
        ) : null}
      </div>
    </section>
  );
}
