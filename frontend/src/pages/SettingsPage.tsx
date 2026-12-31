import React, { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  AlertTriangle,
  ChevronRight,
  Database,
  FileText,
  HardDrive,
  LogIn,
  LogOut,
  Mail,
  Monitor,
  Moon,
  PauseCircle,
  Shield,
  Sun,
  Trash2,
  User as UserIcon,
  Users,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useTheme } from '../context/ThemeContext';
import { offlineStore } from '../services/offlineStore';
import {
  deleteAccount,
  extractErrorMessage,
  getSoloProfile,
  updateSoloProfile,
} from '../services/api';
import type { SoloProfileResponse, ThemePreference } from '../types';

export const SettingsPage: React.FC = () => {
  const navigate = useNavigate();
  const { user, logout } = useAuth();
  const { preference, setPreference } = useTheme();

  const [storage, setStorage] = useState({
    tripCount: 0,
    destinationCount: 0,
    pendingCount: 0,
    approxKb: 0,
  });
  const [clearingCache, setClearingCache] = useState(false);
  const [cacheMessage, setCacheMessage] = useState<string | null>(null);

  // Solo Matching status
  const [soloProfile, setSoloProfile] = useState<SoloProfileResponse | null>(null);
  const [soloLoading, setSoloLoading] = useState(false);
  const [soloBusy, setSoloBusy] = useState(false);

  // Inline Delete Account Modal
  const [deleteModalOpen, setDeleteModalOpen] = useState(false);
  const [deletePassword, setDeletePassword] = useState('');
  const [deleteConfirm, setDeleteConfirm] = useState('');
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const refreshStorage = async () => {
    const usage = await offlineStore.getStorageUsage();
    setStorage(usage);
  };

  useEffect(() => {
    void refreshStorage();
  }, []);

  useEffect(() => {
    if (!user) {
      setSoloProfile(null);
      return;
    }
    let active = true;
    setSoloLoading(true);
    getSoloProfile()
      .then((prof) => {
        if (active) setSoloProfile(prof);
      })
      .catch(() => {
        if (active) setSoloProfile(null);
      })
      .finally(() => {
        if (active) setSoloLoading(false);
      });
    return () => {
      active = false;
    };
  }, [user]);

  const handleQuickPauseSolo = async () => {
    if (!soloProfile) return;
    setSoloBusy(true);
    try {
      const updated = await updateSoloProfile({
        is_enabled: false,
        visibility_status: 'paused',
      });
      setSoloProfile(updated);
    } finally {
      setSoloBusy(false);
    }
  };

  const soloStatusLabel = !soloProfile
    ? 'Off'
    : soloProfile.is_enabled && soloProfile.visibility_status === 'active'
      ? 'Active'
      : soloProfile.is_18_plus
        ? 'Paused'
        : 'Off';

  const handleClearCache = async () => {
    const ok = window.confirm(
      'Clear all offline cached trips and city data on this device? Trips synced to your account remain safe on the server.'
    );
    if (!ok) return;
    setClearingCache(true);
    setCacheMessage(null);
    try {
      await offlineStore.clearAll();
      await refreshStorage();
      setCacheMessage('Offline cache cleared.');
    } finally {
      setClearingCache(false);
    }
  };

  const handleConfirmDeleteAccount = async (e: React.FormEvent) => {
    e.preventDefault();
    setDeleteError(null);
    if (deleteConfirm !== 'DELETE') {
      setDeleteError('Please type DELETE in all caps to confirm.');
      return;
    }
    setDeleteBusy(true);
    try {
      await deleteAccount({
        password: deletePassword || undefined,
        confirm_text: deleteConfirm,
        requested_via: 'web_form',
      });
      await offlineStore.clearAll();
      logout();
      setDeleteModalOpen(false);
      navigate('/plan');
    } catch (err) {
      setDeleteError(extractErrorMessage(err, 'Could not delete account.'));
    } finally {
      setDeleteBusy(false);
    }
  };

  const THEME_OPTIONS: Array<{
    value: ThemePreference;
    label: string;
    icon: React.FC<{ className?: string }>;
  }> = [
    { value: 'system', label: 'System', icon: Monitor },
    { value: 'light', label: 'Light', icon: Sun },
    { value: 'dark', label: 'Dark', icon: Moon },
  ];

  return (
    <div className="max-w-3xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      <header>
        <h1 className="text-2xl font-extrabold tracking-tight text-ink dark:text-night-ink">
          Settings
        </h1>
        <p className="text-sm text-muted dark:text-night-muted">
          Account, appearance, offline cache, and privacy controls.
        </p>
      </header>

      {/* Account Section */}
      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-4">
        <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-muted dark:text-night-muted">
          <UserIcon className="w-4 h-4" />
          Account
        </div>

        {user ? (
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3 min-w-0">
              <div className="w-11 h-11 rounded-full bg-tealfold/15 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright flex items-center justify-center font-bold text-base shrink-0">
                {(user.display_name || 'U').slice(0, 1).toUpperCase()}
              </div>
              <div className="min-w-0">
                <p className="text-sm font-bold text-ink dark:text-night-ink truncate">
                  {user.display_name}
                </p>
                <p className="text-xs text-muted dark:text-night-muted truncate">
                  {user.email}
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={logout}
              className="inline-flex items-center gap-2 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-tealfold px-4 py-2.5 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[42px]"
            >
              <LogOut className="w-4 h-4" />
              Sign Out
            </button>
          </div>
        ) : (
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1 max-w-md">
              <p className="text-sm font-semibold text-ink dark:text-night-ink">
                Planning in guest mode
              </p>
              <p className="text-xs text-muted dark:text-night-muted">
                Planning works without signing in. Create a free account anytime to sync trips across devices.
              </p>
            </div>
            <Link
              to="/auth"
              className="inline-flex items-center gap-2 rounded-xl bg-tealfold hover:bg-tealfold-hover text-white font-semibold px-4 py-2.5 text-xs transition min-h-[42px]"
            >
              <LogIn className="w-4 h-4" />
              Sign In / Create Account
            </Link>
          </div>
        )}
      </section>

      {/* Solo Meetups & 18+ Status */}
      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-3">
        <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-muted dark:text-night-muted">
          <Users className="w-4 h-4" />
          Solo Meetups
        </div>
        {user ? (
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <p className="text-sm font-semibold text-ink dark:text-night-ink">
                  Solo Matching:{' '}
                  <span
                    className={
                      soloStatusLabel === 'Active'
                        ? 'text-tealfold dark:text-tealfold-bright'
                        : 'text-muted dark:text-night-muted'
                    }
                  >
                    {soloLoading ? 'Checking…' : soloStatusLabel}
                  </span>
                </p>
                {!soloLoading && soloProfile && (
                  <span className="px-2 py-0.5 rounded-full text-[11px] font-semibold bg-paper dark:bg-night border border-stoneLine dark:border-night-border text-muted dark:text-night-muted">
                    {soloProfile.is_18_plus ? '18+ Verified' : '18+ Not Verified'}
                  </span>
                )}
              </div>
              <p className="text-xs text-muted dark:text-night-muted">
                Opt-in city &amp; date overlap waitlist. Never tracks hotels or live GPS.
              </p>
            </div>

            <div className="flex items-center gap-2">
              {soloStatusLabel === 'Active' && (
                <button
                  type="button"
                  disabled={soloBusy}
                  onClick={() => void handleQuickPauseSolo()}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-amberfold px-3.5 py-2.5 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[42px]"
                >
                  <PauseCircle className="w-4 h-4 text-amberfold" />
                  {soloBusy ? 'Pausing…' : 'Pause'}
                </button>
              )}
              <Link
                to="/meetups"
                className="inline-flex items-center gap-1.5 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-tealfold px-4 py-2.5 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[42px]"
              >
                Manage Solo Meetups
                <ChevronRight className="w-4 h-4 text-muted" />
              </Link>
            </div>
          </div>
        ) : (
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1">
              <p className="text-sm font-semibold text-ink dark:text-night-ink">
                Solo Matching: Off
              </p>
              <p className="text-xs text-muted dark:text-night-muted">
                Sign in and verify 18+ to join a double-blind city waitlist.
              </p>
            </div>
            <Link
              to="/meetups"
              className="inline-flex items-center gap-1.5 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-tealfold px-4 py-2.5 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[42px]"
            >
              Learn More
              <ChevronRight className="w-4 h-4 text-muted" />
            </Link>
          </div>
        )}
      </section>

      {/* Appearance Section */}
      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-3">
        <h2 className="text-xs font-bold uppercase tracking-wider text-muted dark:text-night-muted">
          Appearance
        </h2>
        <div className="grid grid-cols-3 gap-2">
          {THEME_OPTIONS.map(({ value, label, icon: Icon }) => {
            const active = preference === value;
            return (
              <button
                key={value}
                type="button"
                onClick={() => setPreference(value)}
                className={`flex items-center justify-center gap-2 rounded-xl border px-3 py-2.5 text-sm font-semibold transition min-h-[44px] ${
                  active
                    ? 'border-tealfold bg-tealfold/10 text-tealfold dark:border-tealfold-bright dark:bg-tealfold-bright/15 dark:text-tealfold-bright'
                    : 'border-stoneLine dark:border-night-border bg-paper dark:bg-night text-ink dark:text-night-ink hover:border-tealfold/50'
                }`}
              >
                <Icon className="w-4 h-4" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* Offline Storage Card */}
      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-3">
        <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-muted dark:text-night-muted">
          <HardDrive className="w-4 h-4" />
          Offline Storage
        </div>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <p className="text-sm font-semibold text-ink dark:text-night-ink">
              {storage.tripCount} cached {storage.tripCount === 1 ? 'trip' : 'trips'} · ~
              {storage.approxKb} KB
            </p>
            <p className="text-xs text-muted dark:text-night-muted">
              {storage.destinationCount} cities cached for offline browsing
              {storage.pendingCount > 0
                ? ` · ${storage.pendingCount} edit(s) waiting to sync`
                : ''}
            </p>
          </div>
          <button
            type="button"
            disabled={clearingCache}
            onClick={handleClearCache}
            className="inline-flex items-center gap-1.5 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-terracotta px-4 py-2.5 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[42px]"
          >
            <Database className="w-4 h-4" />
            Clear offline cache
          </button>
        </div>
        {cacheMessage && (
          <p className="text-xs font-medium text-tealfold dark:text-tealfold-bright">
            {cacheMessage}
          </p>
        )}
      </section>

      {/* Trust & Legal */}
      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card overflow-hidden">
        <div className="px-5 py-3.5 border-b border-stoneLine dark:border-night-border text-xs font-bold uppercase tracking-wider text-muted dark:text-night-muted">
          Trust &amp; Legal
        </div>
        <div className="divide-y divide-stoneLine/70 dark:divide-night-border/70">
          <a
            href="mailto:support@travel-planner-ai.com"
            className="flex items-center justify-between px-5 py-3.5 text-sm font-medium text-ink dark:text-night-ink hover:bg-paper dark:hover:bg-night transition min-h-[48px]"
          >
            <span className="flex items-center gap-3">
              <Mail className="w-4 h-4 text-tealfold dark:text-tealfold-bright" />
              Support (support@travel-planner-ai.com)
            </span>
            <ChevronRight className="w-4 h-4 text-muted" />
          </a>

          {[
            { to: '/privacy', label: 'Privacy Policy', icon: Shield },
            { to: '/terms', label: 'Terms of Service', icon: FileText },
            { to: '/safety', label: 'Safety & Community Guidelines', icon: Shield },
            { to: '/attributions', label: 'Data Attributions', icon: FileText },
          ].map(({ to, label, icon: Icon }) => (
            <Link
              key={to}
              to={to}
              className="flex items-center justify-between px-5 py-3.5 text-sm font-medium text-ink dark:text-night-ink hover:bg-paper dark:hover:bg-night transition min-h-[48px]"
            >
              <span className="flex items-center gap-3">
                <Icon className="w-4 h-4 text-tealfold dark:text-tealfold-bright" />
                {label}
              </span>
              <ChevronRight className="w-4 h-4 text-muted" />
            </Link>
          ))}
        </div>
      </section>

      {/* Danger Zone */}
      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-terracotta/30 shadow-card p-5 space-y-3">
        <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-terracotta dark:text-terracotta-bright">
          <AlertTriangle className="w-4 h-4" />
          Danger Zone
        </div>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1 max-w-md">
            <p className="text-sm font-semibold text-ink dark:text-night-ink">
              Delete Account
            </p>
            <p className="text-xs text-muted dark:text-night-muted">
              Permanently remove your account, saved trips, and linked sign-in data.
            </p>
          </div>
          {user ? (
            <button
              type="button"
              onClick={() => {
                setDeleteError(null);
                setDeletePassword('');
                setDeleteConfirm('');
                setDeleteModalOpen(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-xl bg-terracotta hover:bg-terracotta/90 text-white font-semibold px-4 py-2.5 text-xs transition min-h-[42px]"
            >
              <Trash2 className="w-4 h-4" />
              Delete Account
            </button>
          ) : (
            <Link
              to="/delete-account"
              className="inline-flex items-center gap-1.5 rounded-xl border border-terracotta/40 text-terracotta dark:text-terracotta-bright hover:bg-terracotta-soft dark:hover:bg-terracotta/15 font-semibold px-4 py-2.5 text-xs transition min-h-[42px]"
            >
              <Trash2 className="w-4 h-4" />
              Account Deletion Form
            </Link>
          )}
        </div>
      </section>

      <footer className="text-center text-xs text-muted dark:text-night-muted pt-2 pb-4">
        Maps by OpenFreeMap / © OpenMapTiles · © OpenStreetMap contributors (ODbL) · Weather by Open-Meteo (CC BY 4.0)
      </footer>

      {/* Inline Delete Account Confirmation Modal */}
      {deleteModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-end md:items-center justify-center bg-black/60 backdrop-blur-xs p-0 md:p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-account-modal-title"
        >
          <form
            onSubmit={handleConfirmDeleteAccount}
            className="w-full md:max-w-md rounded-t-3xl md:rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-sheet p-5 pb-[calc(1.25rem+env(safe-area-inset-bottom))] md:p-6 space-y-4"
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <h2
                  id="delete-account-modal-title"
                  className="text-base font-bold text-terracotta dark:text-terracotta-bright"
                >
                  Permanently delete account?
                </h2>
                <p className="text-xs text-muted dark:text-night-muted mt-0.5">
                  This deletes your profile, itineraries, and device tokens immediately. Salted non-personal audit hashes are retained for legal compliance.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setDeleteModalOpen(false)}
                aria-label="Close"
                className="p-2 rounded-xl text-muted hover:text-ink dark:hover:text-night-ink"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {deleteError && (
              <div className="rounded-xl bg-terracotta-soft dark:bg-terracotta/20 px-3.5 py-2.5 text-xs text-terracotta dark:text-terracotta-bright">
                {deleteError}
              </div>
            )}

            <div>
              <label className="block text-xs font-semibold text-ink dark:text-night-ink mb-1">
                Current password
              </label>
              <input
                type="password"
                required
                value={deletePassword}
                onChange={(e) => setDeletePassword(e.target.value)}
                placeholder="Enter your password"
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
                value={deleteConfirm}
                onChange={(e) => setDeleteConfirm(e.target.value)}
                placeholder="DELETE"
                className="w-full rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night px-3.5 py-2.5 text-sm font-mono min-h-[44px]"
              />
            </div>

            <div className="flex gap-2.5 pt-1">
              <button
                type="submit"
                disabled={deleteBusy || deleteConfirm !== 'DELETE'}
                className="flex-1 rounded-xl bg-terracotta hover:bg-terracotta/90 disabled:opacity-50 text-white font-bold py-3 px-4 text-sm transition min-h-[44px]"
              >
                {deleteBusy ? 'Deleting…' : 'Delete permanently'}
              </button>
              <button
                type="button"
                onClick={() => setDeleteModalOpen(false)}
                className="flex-1 rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night font-semibold py-3 px-4 text-sm min-h-[44px]"
              >
                Cancel
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
