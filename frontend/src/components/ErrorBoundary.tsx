import React from 'react';
import { RefreshCw, RotateCcw } from 'lucide-react';

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  State
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      message: error?.message || 'An unexpected rendering error occurred.',
    };
  }

  componentDidCatch(error: Error) {
    console.error('[Dayfold ErrorBoundary]', error);
  }

  handleReload = () => {
    window.location.reload();
  };

  handleResetToPlan = () => {
    this.setState({ hasError: false, message: '' });
    window.location.assign('/plan');
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-dvh flex items-center justify-center bg-paper dark:bg-night px-6 py-12">
          <div className="max-w-md w-full rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border p-6 shadow-card text-center space-y-4">
            <img
              src="/icons/favicon.svg"
              alt="Dayfold"
              className="w-12 h-12 mx-auto rounded-xl"
            />
            <h1 className="text-xl font-bold text-ink dark:text-night-ink">
              Something went sideways
            </h1>
            <p className="text-sm text-muted dark:text-night-muted">
              {this.state.message}
            </p>
            <div className="flex flex-col sm:flex-row gap-2.5 pt-2">
              <button
                type="button"
                onClick={this.handleReload}
                className="flex-1 inline-flex items-center justify-center gap-2 rounded-xl bg-tealfold hover:bg-tealfold-hover text-white font-semibold px-4 py-3 text-sm transition"
              >
                <RefreshCw className="w-4 h-4" />
                Reload page
              </button>
              <button
                type="button"
                onClick={this.handleResetToPlan}
                className="flex-1 inline-flex items-center justify-center gap-2 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night text-ink dark:text-night-ink font-semibold px-4 py-3 text-sm transition hover:border-tealfold"
              >
                <RotateCcw className="w-4 h-4" />
                Back to Plan
              </button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
