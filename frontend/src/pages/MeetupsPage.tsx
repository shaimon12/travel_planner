import React from 'react';
import { Link } from 'react-router-dom';
import {
  CalendarRange,
  Coffee,
  EyeOff,
  ShieldCheck,
  UserCheck,
  Users,
} from 'lucide-react';

const PRINCIPLES = [
  {
    icon: EyeOff,
    title: 'Opt-in only — off by default',
    body: 'Solo Meetups never activates automatically. Your trips stay private unless you explicitly opt in for a specific destination window.',
  },
  {
    icon: CalendarRange,
    title: 'City & date buckets only',
    body: 'Matching uses only your destination city and overlapping travel dates. Dayfold never collects live GPS location or hotel addresses.',
  },
  {
    icon: Coffee,
    title: 'Small public venues first',
    body: 'Meetups start in small-group public spots like cafes, museum lobbies, or walking tours — before any 1-on-1 direct messaging is unlocked.',
  },
  {
    icon: UserCheck,
    title: '18+ gated & community moderated',
    body: 'Every participant attests 18+ eligibility and agrees to community guidelines with instant blocking, reporting, and keyword filters.',
  },
];

export const MeetupsPage: React.FC = () => {
  return (
    <div className="max-w-3xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
      <header className="space-y-2">
        <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright">
          <Users className="w-3.5 h-3.5" />
          Coming Next · Waitlist Rollout
        </span>
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-ink dark:text-night-ink">
          Dayfold Solo Meetups
        </h1>
        <p className="text-sm sm:text-base text-muted dark:text-night-muted">
          Low-pressure, privacy-first coffee and museum hangouts for solo travelers visiting the same city on overlapping dates.
        </p>
      </header>

      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 sm:p-6 space-y-3">
        <h2 className="text-base font-bold text-ink dark:text-night-ink">
          Why a waitlist-first rollout?
        </h2>
        <p className="text-sm text-muted dark:text-night-muted leading-relaxed">
          Empty meetup feeds help nobody. Solo Meetups launches city-by-city once enough opted-in travelers overlap in the same destination window. Live waitlist signup opens in the next release — meanwhile, you can plan and save offline itineraries freely without an account.
        </p>
      </section>

      <section className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        {PRINCIPLES.map(({ icon: Icon, title, body }) => (
          <div
            key={title}
            className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 space-y-2"
          >
            <div className="w-9 h-9 rounded-xl bg-tealfold/10 dark:bg-tealfold-bright/15 text-tealfold dark:text-tealfold-bright flex items-center justify-center">
              <Icon className="w-5 h-5" />
            </div>
            <h3 className="text-sm font-bold text-ink dark:text-night-ink">
              {title}
            </h3>
            <p className="text-xs sm:text-sm text-muted dark:text-night-muted leading-relaxed">
              {body}
            </p>
          </div>
        ))}
      </section>

      <section className="rounded-2xl bg-surface dark:bg-night-surface border border-stoneLine dark:border-night-border shadow-card p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-start gap-3">
          <ShieldCheck className="w-5 h-5 text-tealfold dark:text-tealfold-bright shrink-0 mt-0.5" />
          <div>
            <p className="text-sm font-bold text-ink dark:text-night-ink">
              Read our Safety &amp; Community Standards
            </p>
            <p className="text-xs text-muted dark:text-night-muted">
              Zero-tolerance enforcement, reporting flows, and privacy protections.
            </p>
          </div>
        </div>
        <Link
          to="/safety"
          className="inline-flex items-center justify-center rounded-xl border border-stoneLine dark:border-night-border bg-paper dark:bg-night hover:border-tealfold px-4 py-2.5 text-xs font-semibold text-ink dark:text-night-ink transition min-h-[42px]"
        >
          View Safety Guidelines
        </Link>
      </section>
    </div>
  );
};
