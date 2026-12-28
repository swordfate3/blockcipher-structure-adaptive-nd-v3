import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export default class ErrorBoundary extends Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || "页面渲染遇到未预期异常",
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Cipher Agent UI ErrorBoundary caught:", error, info);
  }

  handleReset = () => {
    this.setState({ hasError: false, message: "" });
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="view" style={{ maxWidth: 720, margin: "40px auto" }}>
          <section className="card">
            <div className="error-box" style={{ marginBottom: 14 }}>
              <AlertTriangle size={16} className="icon" />
              <span>界面渲染异常：{this.state.message}</span>
            </div>
            <div style={{ display: "flex", gap: 10 }}>
              <button
                type="button"
                className="btn btn-primary"
                onClick={this.handleReset}
              >
                <RefreshCw size={14} /> 尝试恢复视图
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => window.location.reload()}
              >
                刷新页面
              </button>
            </div>
          </section>
        </div>
      );
    }
    return this.props.children;
  }
}
