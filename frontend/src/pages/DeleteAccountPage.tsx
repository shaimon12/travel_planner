import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { AlertTriangle, ArrowLeft, CheckCircle2, Loader2, Trash2 } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import {
  deleteAccount,
  extractErrorMessage,
  submitPublicDeletionRequest,
} from '../services/api';
import { offlineStore } from '../services/offlineStore';

export const DeleteAccountPage: React.FC = () => {
  const { user, logout } = useAuth();

  // Signed-in immediate deletion state
  const [password, setPassword] = useState('');
  const [confirmText, setConfirmText] = useState('');

  // Signed-out web form state
  const [email, setEmail] = useState('');
  const [notes, setNotes] = useState('');

  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const handleImmediateDelete = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    if (confirmText !== 'DELETE') {
      setErrorMsg('Type DELETE in capital letters to confirm.');
      return;
    }
    setBusy(true);
    try {
      const res = await deleteAccount({
        password: password || undefined,
        confirm_text: confirmText,
        requested_via: 'web_form',
      });
      await offlineStore.clearAll();
      logout();
      setSuccessMsg(res.message);
    } catch (err) {
      setErrorMsg(extractErrorMessage(err, 'Could not delete account.'));
    } finally {
      setBusy(false);
    }
  };

  const handlePublicRequest = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setBusy(true);
    try {
      const res = await submitPublicDeletionRequest({
        email: email.trim(),
        notes: notes.trim() || undefined,
      });
      setSuccessMsg(res.message);
      setEmail('');
      setNotes('');
    } catch (err) {
      setErrorMsg(
        extractErrorMessage(err, 'Could not submit your request right now.')
      );
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-dvh bg-paper dark:bg-night px-4 py-10">
      <div className="max-w-lg mx-auto space-y-5">
        <Link
          to="/plan"
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-muted dark:text-night-muted hover:text-ink dark:hover:text-night-ink"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Dayfold
        </Link>

        <div className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-6 space-y-5">
          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-xl bg-terracotta-soft dark:bg-terracotta/20 text-terracotta dark:text-terracotta-bright flex items-center justify-center shrink-0">
              <AlertTriangle className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-xl font-extrabold text-ink dark:text-night-ink">
                Delete Your Dayfold Account
              </h1>
              <p className="text-xs text-muted dark:text-night-muted mt-0.5">
                Permanent removal of your account profile, saved trips, and linked sign-in credentials.
              </p>
            </div>
          </div>

          <div className="rounded-xl bg-paper dark:bg-night border border-stoneLine dark:border-night-border p-4 text-xs text-muted dark:text-night-muted space-y-1.5 leading-relaxed">
            <p className="font-semibold text-ink dark:text-night-ink">
              What gets deleted vs. retained:
            </p>
            <p>
              • Deleted immediately: your user profile, email, sign-in identities, saved trips, checklists, and device push tokens.
            </p>
            <p>
              • Anonymized / retained for legal &amp; safety compliance: salted non-personal HMAC audit hashes on consent logs, deletion records, and moderation logs, plus scrubbed message placeholders.
            </p>
          </div>

          {successMsg ? (
            <div className="rounded-xl bg-tealfold/10 dark:bg-tealfold-bright/15 border border-tealfold/20 p-4 flex items-start gap-3">
              <CheckCircle2 className="w-5 h-5 text-tealfold dark:text-tealfold-bright shrink-0 mt-0.5" />
              <div className="space-y-2">
                <p className="text-sm font-semibold text-ink dark:text-night-ink">
                  {successMsg}
                </p>
                <Link
                  to="/plan"
                  className="inline-block text-xs font-semibold text-tealfold dark:text-tealfold-bright underline"
                >
                  Return to Dayfold
                </Link>
              </div>
            </div>
          ) : user ? (
            <form onSubmit={handleImmediateDelete} className="space-y-4">
              <p className="text-xs text-muted dark:text-night-muted">
                Signed in as{' '}
                <span className="font-semibold text-ink dark:text-night-ink">
                  {user.email}
                </span>
                . Confirm below to delete immediately.
              </p>

              {errorMsg && (
                <div className="rounded-xl bg-terracotta-soft dark:bg-terracotta/20 px-3.5 py-2.5 text-xs text-terracotta dark:text-terracotta-bright">
                  {errorMsg}
                </div>
              )}

              <div>
                <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                  Password
                </label>
                <input
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm min-h-[44px]"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                  Type <span className="font-mono font-bold">DELETE</span> to confirm
                </label>
                <input
                  type="text"
                  required
                  value={confirmText}
                  onChange={(e) => setConfirmText(e.target.value)}
                  placeholder="DELETE"
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm font-mono min-h-[44px]"
                />
              </div>

              <button
                type="submit"
                disabled={busy || confirmText !== 'DELETE'}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-terracotta hover:bg-terracotta/90 disabled:opacity-50 text-white font-bold py-3 px-4 text-sm transition min-h-[48px]"
              >
                {busy ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <Trash2 className="w-4 h-4" />
                )}
                Delete my account permanently
              </button>
            </form>
          ) : (
            <form onSubmit={handlePublicRequest} className="space-y-4">
              <p className="text-xs text-muted dark:text-night-muted">
                Not signed in? Enter the email address associated with your account to submit a deletion request, or{' '}
                <Link
                  to="/auth"
                  className="font-semibold text-tealfold dark:text-tealfold-bright underline"
                >
                  sign in
                </Link>{' '}
                for instant self-service deletion.
              </p>

              {errorMsg && (
                <div className="rounded-xl bg-terracotta-soft dark:bg-terracotta/20 px-3.5 py-2.5 text-xs text-terracotta dark:text-terracotta-bright">
                  {errorMsg}
                </div>
              )}

              <div>
                <label
                  htmlFor="del-email"
                  className="block text-xs font-semibold text-ink dark:text-night-ink mb-1"
                >
                  Account email address
                </label>
                <input
                  id="del-email"
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="you@example.com"
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm min-h-[44px]"
                />
              </div>

              <div>
                <label
                  htmlFor="del-notes"
                  className="block text-xs font-semibold text-ink dark:text-night-ink mb-1"
                >
                  Optional note
                </label>
                <textarea
                  id="del-notes"
                  rows={3}
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Any helpful context (optional)"
                  className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm"
                />
              </div>

              <button
                type="submit"
                disabled={busy}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-terracotta hover:bg-terracotta/90 disabled:opacity-60 text-white font-bold py-3 px-4 text-sm transition min-h-[48px]"
              >
                {busy ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <Trash2 className="w-4 h-4" />
                )}
                Submit deletion request
              </button>
            </form>
          )}

          <p className="text-xs text-muted dark:text-night-muted text-center">
            Need help? Contact{' '}
            <a
              href="mailto:support@travel-planner-ai.com"
              className="font-semibold text-tealfold dark:text-tealfold-bright underline"
            >
              support@travel-planner-ai.com
            </a>
          </p>
        </div>
      </div>
    </div>
  );
};
