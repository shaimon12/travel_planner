import React from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import {
  Briefcase,
  Compass,
  Monitor,
  Moon,
  Settings,
  Sun,
  Users,
} from 'lucide-react';
import { useTheme } from '../context/ThemeContext';
import { useAuth } from '../context/AuthContext';

const NAV_ITEMS = [
  { to: '/plan', label: 'Plan', icon: Compass },
  { to: '/trips', label: 'Trips', icon: Briefcase },
  { to: '/meetups', label: 'Meetups', icon: Users },
  { to: '/settings', label: 'Settings', icon: Settings },
] as const;

export const AppShell: React.FC = () => {
  const { preference, cycleTheme } = useTheme();
  const { user } = useAuth();
  const location = useLocation();

  const ThemeIcon =
    preference === 'light' ? Sun : preference === 'dark' ? Moon : Monitor;

  const isNavActive = (to: string) => {
    if (to === '/plan') {
      return location.pathname === '/' || location.pathname === '/plan';
    }
    return location.pathname === to || location.pathname.startsWith(`${to}/`);
  };

  return (
    <div className="min-h-dvh flex flex-col md:flex-row bg-paper dark:bg-night text-ink dark:text-night-ink">
      {/* Tablet / Desktop Left Navigation Rail */}
      <aside className="hidden md:flex md:flex-col md:w-60 lg:w-64 md:fixed md:inset-y-0 md:left-0 bg-surface dark:bg-night-surface border-r border-stoneLine dark:border-night-border z-30">
        <div className="flex items-center gap-3 px-5 h-16 border-b border-stoneLine dark:border-night-border">
          <img
            src="/icons/favicon.svg"
            alt="Dayfold"
            className="w-8 h-8 rounded-lg shrink-0"
          />
          <span className="text-lg font-bold tracking-tight text-ink dark:text-night-ink">
            Dayfold
          </span>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1" aria-label="Primary navigation">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => {
            const active = isNavActive(to);
            return (
              <NavLink
                key={to}
                to={to}
                className={`flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-semibold transition-colors min-h-[44px] ${
                  active
                    ? 'bg-tealfold/10 text-tealfold dark:bg-tealfold-bright/15 dark:text-tealfold-bright'
                    : 'text-muted dark:text-night-muted hover:bg-paper dark:hover:bg-night-elevated hover:text-ink dark:hover:text-night-ink'
                }`}
              >
                <Icon className="w-5 h-5 shrink-0" />
                <span>{label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="p-3 border-t border-stoneLine dark:border-night-border space-y-2">
          <button
            type="button"
            onClick={cycleTheme}
            className="w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl text-xs font-medium text-muted dark:text-night-muted hover:bg-paper dark:hover:bg-night-elevated hover:text-ink dark:hover:text-night-ink transition min-h-[44px]"
            title="Switch color theme"
          >
            <span className="flex items-center gap-2.5">
              <ThemeIcon className="w-4 h-4" />
              <span>Theme</span>
            </span>
            <span className="capitalize px-2 py-0.5 rounded-md bg-paper dark:bg-night text-ink dark:text-night-ink border border-stoneLine dark:border-night-border">
              {preference}
            </span>
          </button>

          <NavLink
            to={user ? '/settings' : '/auth'}
            className="flex items-center gap-2.5 px-3.5 py-2.5 rounded-xl text-xs font-medium text-muted dark:text-night-muted hover:bg-paper dark:hover:bg-night-elevated transition min-h-[44px]"
          >
            <span className="w-7 h-7 rounded-full bg-tealfold/15 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright flex items-center justify-center font-bold text-xs shrink-0">
              {user ? (user.display_name || 'U').slice(0, 1).toUpperCase() : 'G'}
            </span>
            <div className="min-w-0">
              <p className="font-semibold text-ink dark:text-night-ink truncate">
                {user ? user.display_name : 'Guest mode'}
              </p>
              <p className="text-[11px] text-muted dark:text-night-muted truncate">
                {user ? user.email : 'Sign in to sync'}
              </p>
            </div>
          </NavLink>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex-1 md:pl-60 lg:pl-64 pb-[calc(4.5rem+env(safe-area-inset-bottom))] md:pb-8 min-w-0">
        <Outlet />
      </main>

      {/* Mobile Bottom 4-Tab Navigation Bar */}
      <nav
        aria-label="Mobile navigation"
        className="md:hidden fixed bottom-0 inset-x-0 z-40 bg-surface/95 dark:bg-night-surface/95 backdrop-blur-md border-t border-stoneLine dark:border-night-border pb-safe"
      >
        <div className="grid grid-cols-4 max-w-lg mx-auto">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => {
            const active = isNavActive(to);
            return (
              <NavLink
                key={to}
                to={to}
                className={`flex flex-col items-center justify-center gap-0.5 py-2 min-h-[56px] text-[11px] font-semibold transition-colors ${
                  active
                    ? 'text-tealfold dark:text-tealfold-bright'
                    : 'text-muted dark:text-night-muted'
                }`}
              >
                <Icon className="w-5 h-5" strokeWidth={active ? 2.4 : 1.9} />
                <span>{label}</span>
              </NavLink>
            );
          })}
        </div>
      </nav>
    </div>
  );
};
