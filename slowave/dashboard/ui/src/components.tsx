import { withTimeRange } from "./api";
import {
  Fragment,
  useEffect,
  useId,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { navigate, useApi, type Json } from "./api";
import {
  EMPTY,
  formatCount,
  formatDateTime,
  formatDuration,
  formatPercent,
  formatRelative,
  middleEllipsis,
  shortScope,
} from "./format";
import { statusKey, statusLabel, statusTone, type Tone } from "./tones";

export { EMPTY, formatCount, formatDuration };

const root = document.getElementById("root")!;
export const allowActions = root.dataset.allowActions !== "false";
export const refreshMs = Math.max(
  5000,
  Number(localStorage.getItem("slowave-refresh-ms") || root.dataset.refreshMs || 15000),
);
export const version = root.dataset.version || EMPTY;

// Shared glossary used by the effectiveness surface and the memories table so
// the same term is explained identically everywhere it appears.
export const glossary: Record<string, string> = {
  exposed:
    "Context Slowave offered to an agent at activation or recall. Exposure is not use: an item can be exposed and never acted on.",
  retrieved:
    "Unique active memory records admitted into context during the selected period. A memory retrieved multiple times counts once. Coverage is not a measure of memory quality.",
  used: "The agent reported using this item via feedback. 'Used' is an explicit claim, not an inference from exposure. Use is not reinforcement by itself: the reported effect (helped / harmed / no effect / unknown) determines the learning consequence.",
  irrelevant:
    "The agent reported this item as not relevant to the task. Unassessed items are not counted as irrelevant.",
  "no match":
    "A retrieval that returned no admitted memories or procedures (count = 0). Empty does not mean Slowave failed to store memories, only that none were admitted for this task.",
  "feedback complete":
    "A retrieval whose feedback coverage was marked complete, so every exposed item has an explicit assessment. Incomplete coverage means some items are unassessed.",
  reinforced:
    "A 'used' assessment strengthens the memory's salience only when its reported effect is helped or unspecified; a harmed effect reduces salience and no_effect leaves it unchanged. Reinforcement is an effect of use, not proof the memory is correct.",
  helpful:
    "For procedures, the agent reported the procedure helped the task (effect = helped). Helpfulness is distinct from use and from the task outcome: Slowave's context is not necessarily the cause of a task outcome.",
  active_memories:
    "Memory records currently in the active lifecycle state. This is the current library size, not the number retrieved for the selected period.",
  changed_memories:
    "Memory records changed during the selected Home date range. Each record is counted once even if it changed multiple times.",
  active_scopes:
    "Distinct scopes containing at least one active memory record.",
  active_state:
    "Memory records currently in the active lifecycle state.",
  needs_review_state:
    "Memory records currently marked for review because they may need confirmation or correction.",
  stale_state:
    "Memory records currently marked stale because they may be out of date.",
  archived_state:
    "Memory records retained for history but excluded from the active library.",
  retrievals_total:
    "Retrieval operations observed in the selected period and filters. Activations and recalls are counted as retrievals.",
  retrievals_no_match:
    "Retrievals that admitted no memory or procedure. This is not proof that no stored memory was relevant.",
  retrievals_feedback_complete:
    "Retrievals whose exposed items all received explicit feedback. The numerator is complete retrievals; the denominator is all retrievals.",
  retrievals_unknown:
    "Exposed memory and procedure items without an explicit assessment in the selected retrievals. Unknown is not negative evidence.",
  retrievals_demonstrated_value:
    "Feedback-complete retrievals with at least one returned memory assessed as used or returned procedure assessed as helpful. This demonstrates recorded value, not causal impact on task success.",
  activity_context_use:
    "Sessions with complete feedback and retrieval where at least one returned memory was assessed as used or procedure as helpful. This is recorded context use, not proof Slowave caused the outcome.",
};

const iconPaths: Record<string, ReactNode> = {
  home: (
    <>
      <path d="M3 10.5 8 6l5 4.5" />
      <path d="M4.5 9.5V14h7V9.5" />
    </>
  ),
  memory: (
    <>
      <path d="M4 3.5h6.5A1.5 1.5 0 0 1 12 5v8H5.5A1.5 1.5 0 0 1 4 11.5z" />
      <path d="M4 11.5A1.5 1.5 0 0 1 5.5 10H12" />
    </>
  ),
  retrieval: (
    <>
      <path d="M3 5h8" />
      <path d="m9 3 2 2-2 2" />
      <path d="M13 11H5" />
      <path d="m7 9-2 2 2 2" />
    </>
  ),
  procedure: (
    <>
      <path d="M5 3h7v10H5z" />
      <path d="M3 5v8h7" />
      <path d="M7 6h3M7 8.5h3M7 11h2" />
    </>
  ),
  activity: (
    <>
      <path d="M2.5 8h2l1.2-3 2.4 6 1.5-3H13.5" />
    </>
  ),
  graph: (
    <>
      <circle cx="4" cy="5" r="1.5" />
      <circle cx="12" cy="4" r="1.5" />
      <circle cx="8" cy="12" r="1.5" />
      <path d="m5.3 5.4 5.4-.8M4.8 6.2l2.4 4.5M11.2 5.3 8.8 10.8" />
    </>
  ),
  external: (
    <>
      <path d="M9 3h4v4" />
      <path d="m13 3-6 6" />
      <path d="M11 8.5V12a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h3.5" />
    </>
  ),
  diagnostics: (
    <>
      <circle cx="8" cy="8" r="2.2" />
      <path d="M8 2.5v1.3M8 12.2v1.3M2.5 8h1.3M12.2 8h1.3M4.1 4.1l.9.9M11 11l.9.9M11 5l.9-.9M4.1 11.9l.9-.9" />
    </>
  ),
  refresh: (
    <>
      <path d="M13 5V2.5L11.5 4A5.5 5.5 0 1 0 13 9" />
    </>
  ),
  sun: (
    <>
      <circle cx="8" cy="8" r="2.5" />
      <path d="M8 1.5v1M8 13.5v1M1.5 8h1M13.5 8h1M3.4 3.4l.7.7M11.9 11.9l.7.7M11.9 4.1l.7-.7M3.4 12.6l.7-.7" />
    </>
  ),
  moon: <path d="M12.5 10.8A5.5 5.5 0 0 1 5.2 3.5 5.5 5.5 0 1 0 12.5 10.8Z" />,
  copy: (
    <>
      <rect x="5" y="5" width="8" height="8" rx="1" />
      <path d="M3 10V3h7" />
    </>
  ),
  close: <path d="m4 4 8 8M12 4l-8 8" />,
  chevron: <path d="m6 4 4 4-4 4" />,
  warning: (
    <>
      <path d="M8 2.5 14 13H2z" />
      <path d="M8 6v3M8 11.5h.01" />
    </>
  ),
  info: (
    <>
      <circle cx="8" cy="8" r="6" />
      <path d="M8 7v4M8 4.5h.01" />
    </>
  ),
};

export function Icon({ name, size = 16 }: { name: string; size?: number }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {iconPaths[name]}
    </svg>
  );
}

export function Link({
  to,
  children,
  className = "",
  state,
}: {
  to: string;
  children: ReactNode;
  className?: string;
  state?: any;
}) {
  to = withTimeRange(to);
  return (
    <a
      href={to}
      className={className}
      onClick={(event) => {
        if (!event.metaKey && !event.ctrlKey && event.button === 0) {
          event.preventDefault();
          const current = window.location.pathname + window.location.search;
          const routeState = window.history.state;
          const fromInspector = /^\/(memory|retrieval|procedures|activity|sessions)\/[^/]+/.test(window.location.pathname);
          const toInspector = /^\/(memory|retrieval|procedures|activity|sessions)\/[^/]+/.test(to);
          const inspectorContent = document.querySelector<HTMLElement>(".inspector-content");
          navigate(to, {
            state: state ?? (fromInspector
              ? {
                  listUrl: routeState?.listUrl,
                  returnUrl: current,
                  returnState: routeState,
                  returnScrollTop: inspectorContent?.scrollTop || 0,
                  returnFocusHref: (event.currentTarget as HTMLAnchorElement).getAttribute("href"),
                }
              : toInspector ? {
                  listUrl: current,
                  listScrollY: window.scrollY,
                  returnFocusHref: (event.currentTarget as HTMLAnchorElement).getAttribute("href"),
                } : null),
            preserveScroll: fromInspector,
          });
        }
      }}
    >
      {children}
    </a>
  );
}

const navigation = [
  ["/", "Home", "home"],
  ["/memory", "Memories", "memory"],
  ["/procedures", "Procedures", "procedure"],
  ["/retrieval", "Retrieval", "retrieval"],
  ["/sessions", "Sessions", "activity"],
  ["/graph", "Memory graph", "graph"],
  ["/diagnostics", "Diagnostics", "diagnostics"],
] as const;

export function AppShell({
  path,
  children,
}: {
  path: string;
  children: ReactNode;
}) {
  const [theme, setTheme] = useState(
    () => localStorage.getItem("slowave-theme") || "system",
  );
  useEffect(() => {
    const dark =
      theme === "dark" ||
      (theme === "system" &&
        matchMedia("(prefers-color-scheme: dark)").matches);
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    document.documentElement.style.colorScheme = dark ? "dark" : "light";
    localStorage.setItem("slowave-theme", theme);
  }, [theme]);
  const active = (href: string) =>
    href === "/" ? path === "/" : path === href || path.startsWith(`${href}/`);
  const cycleTheme = () =>
    setTheme((old) =>
      old === "system" ? "light" : old === "light" ? "dark" : "system",
    );
  return (
    <div className="app-shell">
      <aside className="side-nav">
        <div className="brand">
          <img src="/img/slowave-logo-small.jpeg" alt="" />
          <div>
            <strong>Slowave</strong>
            <span>Dashboard</span>
          </div>
        </div>
        <nav aria-label="Primary">
          {navigation.map(([href, label, icon]) => (
            <Link key={href} to={href} className={active(href) ? "active" : ""}>
              <Icon name={icon} />
              <span>{label}</span>
            </Link>
          ))}
        </nav>
        <div className="resources-nav">
          <span className="nav-group-label">Resources</span>
          <a href="https://github.com/mrsalty/slowave" target="_blank" rel="noreferrer">
            <Icon name="external" />
            <span>GitHub</span>
            <small aria-hidden="true">↗</small>
          </a>
          <a href="/docs" target="_blank" rel="noreferrer" title="Documentation">
            <Icon name="external" />
            <span>Docs</span>
            <small aria-hidden="true">↗</small>
          </a>
        </div>
        <div className="nav-footer">
          <button
            onClick={cycleTheme}
            aria-label={`Theme: ${theme}. Change theme`}
          >
            <Icon name={theme === "dark" ? "moon" : "sun"} />
            <span>Theme: {theme}</span>
          </button>
        </div>
      </aside>
      <div className="mobile-bar">
        <div className="brand">
          <img src="/img/slowave-logo-small.jpeg" alt="" />
          <strong>Slowave</strong>
        </div>
        <button
          onClick={cycleTheme}
          aria-label={`Theme: ${theme}. Change theme`}
        >
          <Icon name={theme === "dark" ? "moon" : "sun"} />
        </button>
      </div>
      <nav className="mobile-nav" aria-label="Primary">
        {navigation.map(([href, label, icon]) => (
          <Link key={href} to={href} className={active(href) ? "active" : ""}>
            <Icon name={icon} />
            <span>{label}</span>
          </Link>
        ))}
      </nav>
      <main id="main-content">{children}</main>
    </div>
  );
}

export function PageHeader({
  title,
  description,
  updatedAt,
  refreshing,
  onRefresh,
  controls,
  hideRefreshLabel = false,
  hideAutoRefresh = false,
  className = "",
}: {
  title: string;
  description?: string;
  updatedAt?: Date;
  refreshing?: boolean;
  onRefresh?: () => void;
  controls?: ReactNode;
  hideRefreshLabel?: boolean;
  hideAutoRefresh?: boolean;
  className?: string;
}) {
  const [interval, setInterval] = useState(String(refreshMs));
  useEffect(() => {
    document.title = `${title} · Slowave`;
  }, [title]);
  return (
    <header className={`page-header ${className}`}>
      <div>
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      <div className="page-actions">
        {controls}
        {onRefresh && (
          <div className="refresh-status">
            {!hideAutoRefresh && <label className="refresh-interval">
              <span className={hideRefreshLabel ? "sr-only" : undefined}>Auto-refresh</span>
              <select value={interval} onChange={(e) => { localStorage.setItem("slowave-refresh-ms", e.target.value); setInterval(e.target.value); window.location.reload(); }}>
                <option value="5000">5 sec</option><option value="15000">15 sec</option><option value="30000">30 sec</option><option value="60000">1 min</option><option value="300000">5 min</option>
              </select>
            </label>}
            <button
              className="button secondary"
              onClick={onRefresh}
              disabled={refreshing}
            >
              <Icon name="refresh" /> Refresh
            </button>
          </div>
        )}
      </div>
    </header>
  );
}

const toneIcons: Record<Tone, ReactNode> = {
  ok: <path d="m2 5.3 2.1 2.1L8 3" />,
  warn: <path d="M5 1.6 9 8.4H1zM5 4v2M5 7.2h.01" />,
  bad: <path d="m2.4 2.4 5.2 5.2M7.6 2.4 2.4 7.6" />,
  neutral: <path d="M2.5 5h5" />,
  info: <circle cx="5" cy="5" r="2.2" />,
};

export function ToneIcon({ tone }: { tone: Tone }) {
  return (
    <svg className="badge-icon" width="10" height="10" viewBox="0 0 10 10" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {toneIcons[tone]}
    </svg>
  );
}

export function StatusBadge({ value, count, label }: { value?: string | null; count?: number; label?: string }) {
  const key = statusKey(value);
  const tone = statusTone(value);
  return (
    <span className={`status-badge tone-${tone} status-${key.replace(/[^a-z0-9_-]/g, "")}`}>
      <ToneIcon tone={tone} />
      {label ?? statusLabel(value)}
      {count !== undefined ? ` · ${formatCount(count)}` : ""}
    </span>
  );
}

/** Outlined, neutral badge naming the kind of record (Memory, Procedure, Retrieval, Session, Activation, Recall). */
export function TypeBadge({ type, label }: { type: string; label?: string }) {
  return <span className={`type-badge type-${statusKey(type)}`}>{label ?? statusLabel(type)}</span>;
}

/** Scope without the project: prefix; full value in the tooltip; muted placeholder when there is none. */
export function ScopeChip({ scope }: { scope?: string | null }) {
  if (!scope) return <span className="scope-chip scope-none">No scope</span>;
  return <span className="scope-chip" title={scope}>{shortScope(scope)}</span>;
}

export function TimeCell({ ts, absolute = false }: { ts: unknown; absolute?: boolean }) {
  const n = Number(ts);
  if (!ts || !Number.isFinite(n) || n <= 0) return <span className="muted">{EMPTY}</span>;
  const full = formatDateTime(n);
  return (
    <time dateTime={new Date(n * 1000).toISOString()} title={full}>
      {absolute ? full : formatRelative(n)}
    </time>
  );
}

export function IdChip({ value, head = 8, tail = 4 }: { value: string; head?: number; tail?: number }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  const copy = async (event: MouseEvent) => {
    event.stopPropagation();
    try {
      await navigator.clipboard.writeText(value);
      setState("copied");
    } catch {
      setState("failed");
    }
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setState("idle"), 1500);
  };
  return (
    <button type="button" className={`id-chip${state === "copied" ? " is-copied" : ""}`} title={`${value} — click to copy`} onClick={copy}>
      <code>{middleEllipsis(value, head, tail)}</code>
      {state === "copied" ? <svg className="badge-icon" width="12" height="12" viewBox="0 0 10 10" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="m2 5.3 2.1 2.1L8 3" /></svg> : <Icon name="copy" size={12} />}
      <span className="id-chip-state" aria-live="polite">{state === "copied" ? "Copied" : state === "failed" ? "Copy failed" : <span className="sr-only">Copy ID</span>}</span>
    </button>
  );
}

export function FilterChip({ label, onRemove }: { label: ReactNode; onRemove: () => void }) {
  return (
    <button type="button" className="filter-chip" onClick={onRemove}>
      {label}
      <span aria-hidden="true"> ×</span>
      <span className="sr-only"> (remove filter)</span>
    </button>
  );
}

/** Row of removable chips for every active filter plus a Clear all button. Renders nothing when no filter is active. */
export function ActiveFilters({ chips, onClear }: { chips: Array<{ key: string; label: ReactNode; onRemove: () => void }>; onClear: () => void }) {
  if (!chips.length) return null;
  return (
    <div className="filter-chips" aria-label="Active filters">
      {chips.map((chip) => <FilterChip key={chip.key} label={chip.label} onRemove={chip.onRemove} />)}
      <button type="button" className="link-button clear-all" onClick={onClear}>Clear all</button>
    </div>
  );
}

export function KeyValueList({
  items,
  wide = false,
}: {
  items: Array<[ReactNode, ReactNode | null | undefined | false] | null | false | undefined>;
  wide?: boolean;
}) {
  const rows = items.filter((item): item is [ReactNode, ReactNode] => Boolean(item) && (item as any)[1] !== null && (item as any)[1] !== undefined && (item as any)[1] !== false);
  if (!rows.length) return null;
  return (
    <dl className={`key-values${wide ? " wide" : ""}`}>
      {rows.map(([label, value], index) => (
        <Fragment key={index}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </Fragment>
      ))}
    </dl>
  );
}

export function CodeBlock({ children, label }: { children: ReactNode; label?: string }) {
  return <pre className="code-block" aria-label={label} tabIndex={0}>{children}</pre>;
}

/** Drawer section. `collapsed` renders it as a closed details element (used for Technical details). */
export function DetailSection({
  id,
  title,
  actions,
  collapsed = false,
  children,
}: {
  id: string;
  title: ReactNode;
  actions?: ReactNode;
  collapsed?: boolean;
  children: ReactNode;
}) {
  if (collapsed) {
    return (
      <details className="advanced detail-collapsed" id={id}>
        <summary>{title}</summary>
        {children}
      </details>
    );
  }
  return (
    <section className="section detail-section" id={id}>
      <div className="section-header">
        <h2>{title}</h2>
        {actions}
      </div>
      {children}
    </section>
  );
}

/** Column header with a sort button and a tooltip. Sortable headers always carry aria-sort. */
export function SortableTh({
  label,
  column,
  sort,
  dir,
  onSort,
  numeric = false,
  help,
  className = "",
}: {
  label: string;
  column?: string;
  sort?: string;
  dir?: "asc" | "desc";
  onSort?: (column: string) => void;
  numeric?: boolean;
  help?: string;
  className?: string;
}) {
  const sortable = Boolean(column && onSort);
  const active = sortable && sort === column;
  return (
    <th
      scope="col"
      className={`${numeric ? "numeric" : ""} ${className}`.trim() || undefined}
      aria-sort={sortable ? (active ? (dir === "asc" ? "ascending" : "descending") : "none") : undefined}
    >
      {sortable ? <SortButton label={label} active={active} direction={dir} onClick={() => onSort!(column!)} /> : label}
      {help && <DefinitionTooltip label={`${label} definition`}>{help}</DefinitionTooltip>}
    </th>
  );
}

/** Real link that is the accessible name of a table row and opens its detail drawer. */
export function RowLink({ href, onOpen, children }: { href: string; onOpen: () => void; children: ReactNode }) {
  return (
    <a
      className="row-link"
      href={href}
      onClick={(event) => {
        event.stopPropagation();
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return;
        event.preventDefault();
        onOpen();
      }}
    >
      {children}
    </a>
  );
}

export function useColumns(key: string, defaults: readonly string[]) {
  const storageKey = `slowave-columns-v2-${key}`;
  const [visible, setVisible] = useState<string[]>(() => {
    try {
      const raw = localStorage.getItem(storageKey);
      const parsed = raw ? JSON.parse(raw) : null;
      if (Array.isArray(parsed) && parsed.length) return parsed.map(String);
    } catch {
      /* storage unavailable: fall back to defaults */
    }
    return [...defaults];
  });
  const set = (next: string[]) => {
    setVisible(next);
    try {
      localStorage.setItem(storageKey, JSON.stringify(next));
    } catch {
      /* ignore */
    }
  };
  const reset = () => {
    setVisible([...defaults]);
    try {
      localStorage.removeItem(storageKey);
    } catch {
      /* ignore */
    }
  };
  return [visible, set, reset] as const;
}

export function DefinitionTooltip({
  label,
  children,
  inline = false,
}: {
  label: string;
  children: ReactNode;
  inline?: boolean;
}) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const [position, setPosition] = useState<{ top: number; left: number } | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const triggerRef = useRef<HTMLElement>(null);
  const show = () => {
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      const rect = triggerRef.current?.getBoundingClientRect();
      if (!rect) return;
      const width = Math.min(360, Math.max(220, window.innerWidth - 32));
      setPosition({
        top: rect.bottom + 6,
        left: Math.min(Math.max(16, rect.left), Math.max(16, window.innerWidth - width - 16)),
      });
      setOpen(true);
    }, 120);
  };
  const hide = () => {
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setOpen(false), 120);
  };
  useEffect(() => {
    if (!open) return;
    // Escape closes the tooltip first and must not also close the drawer behind it.
    const close = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopImmediatePropagation();
      setOpen(false);
    };
    const dismiss = (event: globalThis.MouseEvent) => {
      if (!triggerRef.current?.contains(event.target as Node)) setOpen(false);
    };
    window.addEventListener("keydown", close, true);
    document.addEventListener("mousedown", dismiss);
    return () => {
      window.removeEventListener("keydown", close, true);
      document.removeEventListener("mousedown", dismiss);
    };
  }, [open]);
  useEffect(() => {
    if (!open) return;
    const reposition = () => {
      const rect = triggerRef.current?.getBoundingClientRect();
      if (!rect) return;
      const width = Math.min(360, Math.max(220, window.innerWidth - 32));
      setPosition({
        top: rect.bottom + 6,
        left: Math.min(Math.max(16, rect.left), Math.max(16, window.innerWidth - width - 16)),
      });
    };
    reposition();
    window.addEventListener("resize", reposition);
    window.addEventListener("scroll", reposition, true);
    return () => {
      window.removeEventListener("resize", reposition);
      window.removeEventListener("scroll", reposition, true);
    };
  }, [open]);
  const toggle = (event?: MouseEvent) => {
    event?.stopPropagation();
    window.clearTimeout(timer.current);
    if (open) {
      setOpen(false);
    } else {
      const rect = triggerRef.current?.getBoundingClientRect();
      if (rect) {
        const width = Math.min(360, Math.max(220, window.innerWidth - 32));
        setPosition({
          top: rect.bottom + 6,
          left: Math.min(Math.max(16, rect.left), Math.max(16, window.innerWidth - width - 16)),
        });
      }
      setOpen(true);
    }
  };
  const tooltip = open && position ? createPortal(
    <span
      className="tooltip definition-tooltip-popover"
      role="tooltip"
      id={id}
      style={{ top: position.top, left: position.left }}
      onMouseEnter={() => window.clearTimeout(timer.current)}
      onMouseLeave={hide}
    >
      {children}
    </span>,
    document.body,
  ) : null;
  return (
    <span className="definition">
      {inline ? (
        <span
          ref={triggerRef}
          className="icon-button definition-trigger"
          role="img"
          aria-label={label}
          aria-describedby={open ? id : undefined}
          onMouseEnter={show}
          onMouseLeave={hide}
          onClick={toggle}
        >
          <Icon name="info" size={14} />
        </span>
      ) : (
        <button
          ref={(element) => {
            triggerRef.current = element;
          }}
          type="button"
          className="icon-button"
          aria-label={label}
          aria-describedby={open ? id : undefined}
          onFocus={show}
          onBlur={hide}
          onMouseEnter={show}
          onMouseLeave={hide}
          onClick={toggle}
        >
          <Icon name="info" size={14} />
        </button>
      )}
      {tooltip}
    </span>
  );
}

export function ScopeSelect({
  value,
  onChange,
}: {
  value: string;
  onChange: (scope: string) => void;
}) {
  const request = useApi<Json>("/api/scopes");
  const scopes: string[] = request.data?.scopes || [];
  return (
    <label>
      Scope
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        <option value="">All scopes</option>
        {scopes.map((scope) => (
          <option key={scope} value={scope}>
            {scope}
          </option>
        ))}
      </select>
    </label>
  );
}
export function ClampedText({ text, lines = 2 }: { text: string; lines?: number }) {
  return <span className="clamp-text" style={lines === 2 ? undefined : { WebkitLineClamp: lines }} title={text && text.length > 90 ? text : undefined}>{text}</span>;
}




export function CopyValue({
  value,
  label = "Copy",
}: {
  value: string;
  label?: string;
}) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  return (
    <button
      type="button"
      className={`copy-value${state === "copied" ? " is-copied" : ""}`}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(value);
          setState("copied");
        } catch {
          setState("failed");
        }
        window.setTimeout(() => setState("idle"), 1500);
      }}
    >
      <code>{value}</code>
      <Icon name="copy" size={14} />
      <span className="copy-state" aria-live="polite">
        {state === "copied" ? "Copied" : state === "failed" ? "Copy failed" : <span className="sr-only">{label}</span>}
      </span>
    </button>
  );
}

export function InlineError({
  error,
  retained,
  retry,
}: {
  error?: string;
  retained?: boolean;
  retry?: () => void;
}) {
  return error ? (
    <div className="notice error" role="alert">
      <Icon name="warning" />
      <div>
        <strong>Could not update this section</strong>
        <span>
          {error}
          {retained ? " · Retaining the last successful data." : ""}
        </span>
      </div>
      {retry && (
        <button className="button secondary" onClick={retry}>
          Retry
        </button>
      )}
    </div>
  ) : null;
}
export function LoadingRows({ rows = 6 }: { rows?: number }) {
  return (
    <div className="skeleton-table" aria-label="Loading">
      <div className="skeleton skeleton-head" />
      {Array.from({ length: rows }, (_, index) => (
        <div className="skeleton skeleton-row" key={index} />
      ))}
    </div>
  );
}
export function MetricCardsSkeleton({ count = 4 }: { count?: number }) {
  return (
    <div className="metric-card-grid metric-card-grid-skeleton" aria-label="Loading summary">
      {Array.from({ length: count }, (_, index) => <div className="metric-card-skeleton" key={index} />)}
    </div>
  );
}
export function EmptyState({
  title,
  children,
  firstRun = false,
  action,
}: {
  title: string;
  children: ReactNode;
  firstRun?: boolean;
  action?: ReactNode;
}) {
  return (
    <div className={`empty-state ${firstRun ? "first-run" : ""}`}>
      {firstRun && (
        <svg viewBox="0 0 80 48" aria-hidden="true">
          <path d="M8 36h15l7-20 10 29 9-20 7 11h16" />
        </svg>
      )}
      <strong>{title}</strong>
      <p>{children}</p>
      {action && <div className="empty-state-action">{action}</div>}
    </div>
  );
}
export function ErrorState({
  title = "Data unavailable",
  error,
  retry,
}: {
  title?: string;
  error?: string;
  retry?: () => void;
}) {
  return (
    <EmptyState title={title}>
      {error || "The requested data could not be loaded."}
      {retry && <button className="button secondary empty-state-retry" onClick={retry}>Retry</button>}
    </EmptyState>
  );
}
export function Section({
  title,
  actions,
  children,
  id,
  className,
}: {
  title?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  id?: string;
  className?: string;
}) {
  return (
    <section className={className ? `section ${className}` : "section"} id={id}>
      {(title || actions) && (
        <div className="section-header">
          <h2>{title}</h2>
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}
export function TableFrame({
  children,
  label,
}: {
  children: ReactNode;
  label: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [wide, setWide] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    // Only wide tables become a horizontal scroll container; otherwise the header sticks to the viewport.
    const measure = () => {
      const table = element.querySelector("table");
      setWide(Boolean(table) && table!.scrollWidth > element.clientWidth + 1);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    const table = element.querySelector("table");
    if (table) observer.observe(table);
    return () => observer.disconnect();
  }, []);
  return (
    <div
      ref={ref}
      className={`table-frame${wide ? " is-wide" : ""}${wide && scrolled ? " is-scrolled" : ""}`}
      role="region"
      aria-label={label}
      tabIndex={wide ? 0 : undefined}
      onScroll={(event) => setScrolled(event.currentTarget.scrollLeft > 0)}
    >
      {children}
    </div>
  );
}
export function SortButton({
  label,
  active,
  direction,
  onClick,
}: {
  label: string;
  active?: boolean;
  direction?: "asc" | "desc";
  onClick: () => void;
}) {
  return (
    <button className="sort-button" onClick={onClick}>
      {label}
      {active && (
        <span aria-hidden="true">{direction === "asc" ? " ↑" : " ↓"}</span>
      )}
    </button>
  );
}

export function ColumnsControl({
  columns,
  visible,
  onChange,
  onReset,
}: {
  columns: readonly { id: string; label: string; description?: string; locked?: boolean }[];
  visible: readonly string[];
  onChange: (next: string[]) => void;
  onReset?: () => void;
}) {
  return (
    <details className="columns-control">
      <summary>Columns <span>{visible.length}/{columns.length}</span></summary>
      <div>
        {columns.map((column) => {
          const checked = visible.includes(column.id);
          return (
            <label key={column.id} title={column.description}>
              <input
                type="checkbox"
                checked={checked}
                disabled={column.locked}
                onChange={() => onChange(checked ? visible.filter((id) => id !== column.id) : columns.map((c) => c.id).filter((id) => id === column.id || visible.includes(id)))}
              />
              {column.label}
            </label>
          );
        })}
        {onReset && <button type="button" className="link-button" onClick={onReset}>Reset to default</button>}
      </div>
    </details>
  );
}

export function Pagination({
  page,
  perPage,
  total,
  onPage,
}: {
  page: number;
  perPage: number;
  total: number;
  onPage: (page: number) => void;
}) {
  const pages = Math.max(1, Math.ceil(total / perPage));
  return (
    <div className="pagination">
      <span>
        {formatCount(total)} {total === 1 ? "result" : "results"} · page {formatCount(page)} of {formatCount(pages)}
      </span>
      <div>
        <button
          className="button secondary"
          disabled={page <= 1}
          onClick={() => onPage(page - 1)}
        >
          Previous
        </button>
        <button
          className="button secondary"
          disabled={page >= pages}
          onClick={() => onPage(page + 1)}
        >
          Next
        </button>
      </div>
    </div>
  );
}

export function Inspector({
  title,
  id,
  label,
  hideLabel = false,
  state,
  sections = [],
  onClose,
  children,
}: {
  title: string;
  id: string;
  label?: string;
  hideLabel?: boolean;
  state?: ReactNode;
  sections?: Array<{ id: string; label: string }>;
  onClose: () => void;
  children: ReactNode;
}) {
  const dialogRef = useRef<HTMLElement>(null);
  const titleId = useId();
  const labelId = useId();
  const [activeSection, setActiveSection] = useState(sections[0]?.id || "");
  const sectionIds = sections.map((section) => section.id).join("|");
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  useEffect(() => {
    const appRoot = document.getElementById("root");
    const wasInert = appRoot?.inert ?? false;
    const wasHidden = appRoot?.getAttribute("aria-hidden");
    const priorFocus = document.activeElement as HTMLElement | null;
    const priorOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    if (appRoot) {
      appRoot.inert = true;
      appRoot.setAttribute("aria-hidden", "true");
    }
    dialogRef.current?.focus();
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        if (event.defaultPrevented) return;
        event.preventDefault();
        onCloseRef.current();
      } else if (event.key === "Tab" && dialogRef.current) {
        const focusable = Array.from(dialogRef.current.querySelectorAll<HTMLElement>(
          'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])',
        ));
        if (!focusable.length) {
          event.preventDefault();
          dialogRef.current.focus();
        } else if (event.shiftKey && document.activeElement === focusable[0]) {
          event.preventDefault();
          focusable.at(-1)?.focus();
        } else if (!event.shiftKey && document.activeElement === focusable.at(-1)) {
          event.preventDefault();
          focusable[0].focus();
        }
      }
    };
    document.addEventListener("keydown", handleKey);
    return () => {
      document.removeEventListener("keydown", handleKey);
      document.body.style.overflow = priorOverflow;
      if (appRoot) {
        appRoot.inert = wasInert;
        if (wasHidden == null) appRoot.removeAttribute("aria-hidden");
        else appRoot.setAttribute("aria-hidden", wasHidden);
      }
      if (priorFocus?.isConnected) priorFocus.focus();
    };
  }, []);
  useEffect(() => {
    const content = dialogRef.current?.querySelector<HTMLElement>(".inspector-content");
    if (!content || !sectionIds) return;
    const observer = new IntersectionObserver((entries) => {
      const visible = entries.filter((entry) => entry.isIntersecting)
        .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
      if (visible?.target.id) setActiveSection(visible.target.id);
    }, { root: content, rootMargin: "-8% 0px -72% 0px", threshold: 0 });
    sectionIds.split("|").forEach((sectionId) => {
      const target = content.querySelector(`#${CSS.escape(sectionId)}`);
      if (target) observer.observe(target);
    });
    return () => observer.disconnect();
  }, [sectionIds, children]);
  const jump = (sectionId: string) => {
    // Scroll inside the drawer only: tabs never add a browser history entry.
    const content = dialogRef.current?.querySelector<HTMLElement>(".inspector-content");
    const target = content?.querySelector<HTMLElement>(`#${CSS.escape(sectionId)}`);
    if (target instanceof HTMLDetailsElement) target.open = true;
    target?.scrollIntoView({ block: "start", behavior: "smooth" });
    setActiveSection(sectionId);
  };
  const moveTab = (event: ReactKeyboardEvent<HTMLElement>, index: number) => {
    const delta = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
    if (!delta && event.key !== "Home" && event.key !== "End") return;
    event.preventDefault();
    const next = event.key === "Home" ? 0 : event.key === "End" ? sections.length - 1 : (index + delta + sections.length) % sections.length;
    jump(sections[next].id);
    (event.currentTarget.parentElement?.children[next] as HTMLElement | undefined)?.focus();
  };
  return createPortal((
    <div
      className="inspector-backdrop"
      onMouseDown={(event) => event.target === event.currentTarget && onClose()}
    >
      <aside ref={dialogRef} className="inspector" data-entity={title.toLowerCase()} aria-labelledby={label ? `${titleId} ${labelId}` : titleId} role="dialog" aria-modal="true" tabIndex={-1}>
        <header>
          <div>
            <span className="entity-type" id={titleId}>{title}</span>
            {label && <strong className={`inspector-label${hideLabel ? " sr-only" : ""}`} id={labelId} title={label}>{label}</strong>}
            <div className="inspector-id">
              <IdChip value={id} />
              {state}
            </div>
          </div>
          <button
            className="icon-button close"
            onClick={onClose}
            aria-label="Close detail"
          >
            <Icon name="close" />
          </button>
        </header>
        {sections.length > 0 && (
          <div className="inspector-sections" role="tablist" aria-label="Sections of this record">
            {sections.map((section, index) => (
              <button
                key={section.id}
                type="button"
                role="tab"
                id={`tab-${section.id}`}
                aria-selected={activeSection === section.id}
                aria-controls={section.id}
                tabIndex={activeSection === section.id ? 0 : -1}
                onClick={() => jump(section.id)}
                onKeyDown={(event) => moveTab(event, index)}
              >
                {section.label}
              </button>
            ))}
          </div>
        )}
        <div className="inspector-content">{children}</div>
      </aside>
    </div>
  ), document.body);
}

const dashboardDateLocale = "en-GB";
void dashboardDateLocale;
/** Full unambiguous local timestamp, e.g. "6 Nov 2026 14:03". */
export const formatDate = (value: any) => formatDateTime(value);
export const relativeDate = (value: any) => formatRelative(value);
export const truncate = (value: any, max = 120) => {
  const text = String(value || "");
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

export const formatRate = (numerator: unknown, denominator: unknown) => {
  const parts = formatRateParts(numerator, denominator);
  return parts ? `${parts.ratio} ${parts.percent}` : EMPTY;
};

export const formatRateParts = (numerator: unknown, denominator: unknown) => {
  if (
    numerator === null || numerator === undefined || numerator === "" ||
    denominator === null || denominator === undefined || denominator === ""
  ) return null;
  const used = Number(numerator);
  const retrieved = Number(denominator);
  if (!Number.isFinite(used) || !Number.isFinite(retrieved)) return null;
  return {
    ratio: `${formatCount(used)} / ${formatCount(retrieved)}`,
    percent: retrieved > 0 ? formatPercent((used / retrieved) * 100) : EMPTY,
  };
};

export const getRatePercent = (numerator: unknown, denominator: unknown) => {
  if (numerator === null || numerator === undefined || numerator === "" || denominator === null || denominator === undefined || denominator === "") return null;
  const used = Number(numerator);
  const retrieved = Number(denominator);
  if (!Number.isFinite(used) || !Number.isFinite(retrieved) || retrieved <= 0) return null;
  return Math.min(100, Math.max(0, (used / retrieved) * 100));
};

export const formatRatePercent = (numerator: unknown, denominator: unknown) => {
  const parts = formatRateParts(numerator, denominator);
  return parts?.percent || EMPTY;
};

export function MetricCard({
  title,
  value,
  tooltip,
  secondary,
  href,
  className = "",
}: {
  title: string;
  value: ReactNode;
  tooltip: string;
  secondary?: ReactNode;
  href?: string;
  className?: string;
}) {
  const displayValue =
    typeof value === "string" ? <strong>{value}</strong> : value;
  const card = (
    <div className={`metric-card effectiveness-card ${className}`}>
      <div className="effectiveness-card-title">
        <span className="effectiveness-card-title-text">{title}</span>
        <DefinitionTooltip label={`${title} definition`}>
          {tooltip}
          {typeof secondary === "string" ? ` ${secondary}` : ""}
        </DefinitionTooltip>
      </div>
      <div className="effectiveness-card-value">{displayValue}</div>
    </div>
  );
  return href ? (
    <Link to={href} className="metric-card-link">
      {card}
    </Link>
  ) : (
    card
  );
}

export function RateMetricCard({
  title,
  numerator,
  denominator,
  tooltip,
  secondary,
  href,
  className = "",
  compact = false,
}: {
  title: string;
  numerator: unknown;
  denominator: unknown;
  tooltip: string;
  secondary?: ReactNode;
  href?: string;
  className?: string;
  compact?: boolean;
}) {
  const parts = formatRateParts(numerator, denominator);
  const empty = denominator == null || Number(denominator) === 0 || !parts;
  return (
    <MetricCard
      title={title}
      value={
        empty ? (
          EMPTY
        ) : (
          <span className="metric-rate-value">
            <span className="metric-rate-percent">{parts.percent}</span>
            {!compact && (
              <span className="metric-rate-ratio">{parts.ratio}</span>
            )}
          </span>
        )
      }
      tooltip={`${tooltip} ${parts ? parts.ratio : "No eligible observations."}${typeof secondary === "string" ? ` ${secondary}` : ""}`}
      href={href}
      className={className}
    />
  );
}

export type ClientInfo = { key: string; name: string };

const DARK_LOGO_CLIENTS = new Set(["codex", "copilot", "cline", "pi"]);

function clientLogo(key: string) {
  if (key === "claude-code" || key === "claude-desktop") return "claude";
  if (key === "codex") return "openai";
  return key;
}

/** Logo (and optionally name) of a supported coding-agent client. */
export function ClientBadge({ client, showName = true }: { client?: ClientInfo | null; showName?: boolean }) {
  if (!client) return <span className="client-badge client-unknown" title="Client not identified">{EMPTY}</span>;
  const base = `/img/clients/${clientLogo(client.key)}`;
  return (
    <span className="client-badge" title={client.name}>
      <img className="client-logo client-logo-light" src={`${base}.svg`} alt="" aria-hidden="true" />
      {DARK_LOGO_CLIENTS.has(client.key) && (
        <img className="client-logo client-logo-dark" src={`${base}-dark.svg`} alt="" aria-hidden="true" />
      )}
      {showName ? <span className="client-name">{client.name}</span> : <span className="sr-only">{client.name}</span>}
    </span>
  );
}

export function ClientStack({ clients }: { clients?: ClientInfo[] | null }) {
  if (!clients || clients.length === 0) return <span className="client-badge client-unknown" title="Client not identified">{EMPTY}</span>;
  return (
    <span className="client-stack">
      {clients.map((client) => <ClientBadge key={client.key} client={client} showName={clients.length === 1} />)}
    </span>
  );
}
