import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ArrowLeft, Loader2, LogIn, UserPlus } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { extractErrorMessage } from '../services/api';

export const AuthPage: React.FC = () => {
  const navigate = useNavigate();
  const { user, login, register, guestTripIds } = useAuth();

  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [displayName, setDisplayName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [acceptedPolicies, setAcceptedPolicies] = useState(false);

  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (user) {
    return (
      <div className="min-h-dvh bg-paper dark:bg-night flex items-center justify-center px-4 py-12">
        <div className="max-w-md w-full rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-6 text-center space-y-4">
          <img
            src="/icons/favicon.svg"
            alt="Dayfold"
            className="w-10 h-10 rounded-xl mx-auto"
          />
          <h1 className="text-xl font-bold text-ink dark:text-night-ink">
            Signed in as {user.display_name}
          </h1>
          <p className="text-sm text-muted dark:text-night-muted">{user.email}</p>
          <div className="flex gap-2.5 pt-2">
            <Link
              to="/trips"
              className="flex-1 rounded-xl bg-tealfold hover:bg-tealfold-hover text-white font-semibold py-3 px-4 text-sm text-center"
            >
              Go to Trips
            </Link>
            <Link
              to="/settings"
              className="flex-1 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night font-semibold py-3 px-4 text-sm text-center text-ink dark:text-night-ink"
            >
              Settings
            </Link>
          </div>
        </div>
      </div>
    );
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);

    if (mode === 'register') {
      if (password.trim().length < 6) {
        setErrorMsg('Password must be at least 6 characters long.');
        return;
      }
      if (!acceptedPolicies) {
        setErrorMsg(
          'Please agree to the Terms of Service and Privacy Policy to create an account.'
        );
        return;
      }
    }

    setBusy(true);
    try {
      if (mode === 'login') {
        await login(email.trim(), password);
      } else {
        await register({
          email: email.trim(),
          password,
          displayName: displayName.trim() || undefined,
          acceptedPolicies: true,
          guestTripId: guestTripIds[0] ?? null,
        });
      }
      navigate('/trips');
    } catch (err) {
      setErrorMsg(
        extractErrorMessage(
          err,
          mode === 'login'
            ? 'Could not sign in. Check your email and password.'
            : 'Could not create your account.'
        )
      );
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-dvh bg-paper dark:bg-night flex flex-col justify-center px-4 py-10">
      <div className="max-w-md w-full mx-auto space-y-5">
        <Link
          to="/plan"
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-muted dark:text-night-muted hover:text-ink dark:hover:text-night-ink"
        >
          <ArrowLeft className="w-4 h-4" />
          Continue without an account
        </Link>

        <div className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-6 space-y-5">
          <div className="flex items-center gap-3">
            <img
              src="/icons/favicon.svg"
              alt="Dayfold"
              className="w-9 h-9 rounded-xl"
            />
            <div>
              <h1 className="text-xl font-extrabold text-ink dark:text-night-ink">
                {mode === 'login' ? 'Sign in to Dayfold' : 'Create your account'}
              </h1>
              <p className="text-xs text-muted dark:text-night-muted">
                Sync saved itineraries across devices.
              </p>
            </div>
          </div>

          {/* Mode Toggle */}
          <div className="grid grid-cols-2 p-1 rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border">
            <button
              type="button"
              onClick={() => {
                setMode('login');
                setErrorMsg(null);
              }}
              className={`py-2 rounded-lg text-xs font-semibold transition min-h-[38px] ${
                mode === 'login'
                  ? 'bg-surface dark:bg-night-surface text-ink dark:text-night-ink shadow-sm'
                  : 'text-muted dark:text-night-muted'
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => {
                setMode('register');
                setErrorMsg(null);
              }}
              className={`py-2 rounded-lg text-xs font-semibold transition min-h-[38px] ${
                mode === 'register'
                  ? 'bg-surface dark:bg-night-surface text-ink dark:text-night-ink shadow-sm'
                  : 'text-muted dark:text-night-muted'
              }`}
            >
              Create Account
            </button>
          </div>

          {mode === 'register' && guestTripIds.length > 0 && (
            <div className="rounded-xl bg-tealfold/10 dark:bg-tealfold-bright/15 border border-tealfold/20 px-3.5 py-2.5 text-xs text-tealfold dark:text-tealfold-bright font-medium">
              Your latest guest trip on this device will automatically attach to your new account.
            </div>
          )}

          {errorMsg && (
            <div className="rounded-xl bg-terracotta-soft dark:bg-terracotta/20 border border-terracotta/30 px-3.5 py-2.5 text-xs text-terracotta dark:text-terracotta-bright">
              {errorMsg}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === 'register' && (
              <div>
                <label
                  htmlFor="auth-name"
                  className="block text-xs font-semibold text-ink dark:text-night-ink mb-1"
                >
                  Display name
                </label>
                <input
                  id="auth-name"
                  type="text"
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  placeholder="Alex"
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm text-ink dark:text-night-ink focus:outline-none focus:ring-2 focus:ring-tealfold min-h-[44px]"
                />
              </div>
            )}

            <div>
              <label
                htmlFor="auth-email"
                className="block text-xs font-semibold text-ink dark:text-night-ink mb-1"
              >
                Email address
              </label>
              <input
                id="auth-email"
                type="email"
                required
                autoComplete="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm text-ink dark:text-night-ink focus:outline-none focus:ring-2 focus:ring-tealfold min-h-[44px]"
              />
            </div>

            <div>
              <label
                htmlFor="auth-password"
                className="block text-xs font-semibold text-ink dark:text-night-ink mb-1"
              >
                Password
              </label>
              <input
                id="auth-password"
                type="password"
                required
                minLength={6}
                autoComplete={
                  mode === 'login' ? 'current-password' : 'new-password'
                }
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={
                  mode === 'register' ? 'At least 6 characters' : 'Your password'
                }
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm text-ink dark:text-night-ink focus:outline-none focus:ring-2 focus:ring-tealfold min-h-[44px]"
              />
            </div>

            {mode === 'register' && (
              <label className="flex items-start gap-2.5 text-xs text-muted dark:text-night-muted cursor-pointer">
                <input
                  type="checkbox"
                  checked={acceptedPolicies}
                  onChange={(e) => setAcceptedPolicies(e.target.checked)}
                  className="mt-0.5 w-4 h-4 rounded border-stoneLine text-tealfold focus:ring-tealfold shrink-0"
                />
                <span>
                  I agree to the{' '}
                  <Link
                    to="/terms"
                    className="font-semibold text-tealfold dark:text-tealfold-bright underline"
                  >
                    Terms of Service
                  </Link>{' '}
                  and{' '}
                  <Link
                    to="/privacy"
                    className="font-semibold text-tealfold dark:text-tealfold-bright underline"
                  >
                    Privacy Policy
                  </Link>
                  .
                </span>
              </label>
            )}

            <button
              type="submit"
              disabled={busy}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-tealfold hover:bg-tealfold-hover disabled:opacity-60 text-white font-bold py-3 px-4 text-sm transition min-h-[48px]"
            >
              {busy ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : mode === 'login' ? (
                <LogIn className="w-4 h-4" />
              ) : (
                <UserPlus className="w-4 h-4" />
              )}
              {mode === 'login' ? 'Sign In' : 'Create Account'}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
};
