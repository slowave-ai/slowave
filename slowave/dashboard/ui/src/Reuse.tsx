import { type Json } from "./api";
import { ClientBadge, MetricCard, Section } from "./components";
import { formatCount } from "./format";

const W = 560, H = 150, LEFT = 40, RIGHT = 12, TOP = 10, BASE = 120;

/** Share of tasks that were delivered memory, and that reported using it, per period. */
export function TaskAdoptionCard({ data }: { data?: Json }) {
  const periods: any[] = (data?.periods || []).filter((p: any) => p.tasks > 0);
  if (periods.length < 1) return null;
  const monthly = data?.granularity === "month";
  const x = (i: number) => LEFT + (i / (periods.length - 1)) * (W - LEFT - RIGHT);
  const y = (pct: number) => BASE - (pct / 100) * (BASE - TOP);
  const pct = (p: any, key: string) => (p[key] / p.tasks) * 100;
  const label = (ts: number) =>
    new Date(ts * 1000).toLocaleDateString([], { timeZone: "UTC", month: "short", ...(monthly ? {} : { day: "numeric" }) });
  const lines = [
    { key: "receiving", name: "Receiving memory", color: "var(--chart-retrieved)" },
    { key: "using", name: "Reporting use", color: "var(--chart-used)" },
  ];
  const last = periods[periods.length - 1];
  const legend = (
    <div className="reuse-legend">
      {lines.map((l) => (
        <span key={l.key}><i style={{ backgroundColor: l.color }} />{l.name} <strong>{Math.round(pct(last, l.key))}%</strong></span>
      ))}
      <span className="muted">{periods.length > 1 ? `latest ${monthly ? "month" : "week"}` : `${formatCount(last.tasks)} ${last.tasks === 1 ? "task" : "tasks"}`}</span>
    </div>
  );
  return (
    <MetricCard
      title="Task adoption"
      tooltip={`Share of tasks started in each ${monthly ? "month" : "week"} (UTC) that were delivered at least one memory or procedure, and that reported using one. The latest period may be partial. Use is agent-reported and does not establish that the task succeeded because of it.`}
      value={
        <div className="reuse-chart">
          {periods.length > 1 ? <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Task adoption by ${monthly ? "month" : "week"}: ${lines.map((l) => `${l.name} ${Math.round(pct(last, l.key))}% latest`).join(", ")}`}>
            {[0, 50, 100].map((v) => (
              <g key={v}>
                <line className="formation-gridline" x1={LEFT} x2={W - RIGHT} y1={y(v)} y2={y(v)} />
                <text className="formation-axis-label" x={LEFT - 8} y={y(v) + 3} textAnchor="end">{v}%</text>
              </g>
            ))}
            {periods.map((p, i) => (
              <text key={p.start} className="formation-axis-label" x={x(i)} y={BASE + 20} textAnchor={i === 0 ? "start" : i === periods.length - 1 ? "end" : "middle"}>{label(p.start)}</text>
            ))}
            {lines.map((l) => (
              <g key={l.key} style={{ color: l.color }}>
                <path d={periods.map((p, i) => `${i ? "L" : "M"} ${x(i)} ${y(pct(p, l.key))}`).join(" ")} fill="none" stroke="currentColor" strokeWidth="2" />
                {periods.map((p, i) => (
                  <circle key={p.start} cx={x(i)} cy={y(pct(p, l.key))} r="4" fill="currentColor">
                    <title>{`${label(p.start)} · ${l.name}: ${Math.round(pct(p, l.key))}% (${formatCount(p[l.key])} of ${formatCount(p.tasks)} tasks)`}</title>
                  </circle>
                ))}
              </g>
            ))}
          </svg> : <div className="reuse-single">Too little history for a trend yet.</div>}
          {legend}
        </div>
      }
    />
  );
}

/** Reported uses of knowledge that another client formed, as a From -> To matrix (scales from 2 to many clients). */
export function CrossClientCard({ data }: { data?: Json }) {
  if (!data || Number(data.clients || 0) < 2) return null;
  const flows: any[] = data.flows || [];
  const involvement = new Map<string, { client: any; uses: number }>();
  for (const f of flows) {
    for (const client of [f.source, f.target]) {
      const entry = involvement.get(client.key) || { client, uses: 0 };
      entry.uses += Number(f.uses);
      involvement.set(client.key, entry);
    }
  }
  const clients = [...involvement.values()].sort((a, b) => b.uses - a.uses).map((e) => e.client);
  const uses = new Map<string, number>(flows.map((f) => [`${f.source.key}>${f.target.key}`, Number(f.uses)]));
  const max = Math.max(1, ...uses.values());
  const compact = clients.length > 3;
  return (
    <MetricCard
      title="Cross-client reuse"
      tooltip="Reported uses of a memory or procedure whose evidence came from a different client than the one using it. Rows are the client that formed the knowledge, columns the client that used it. Source client is inferred from linked evidence sessions, so treat it as an attribution proxy; a memory built from several clients is credited to each. Counts are reported uses, not distinct memories."
      value={
        flows.length ? (
          <div className="reuse-matrix-wrap">
            <table className={`reuse-matrix${compact ? " is-compact" : ""}`}>
              <caption className="sr-only">Reported uses by source client (rows) and consuming client (columns)</caption>
              <thead>
                <tr>
                  <th scope="col" className="reuse-matrix-corner">From / To</th>
                  {clients.map((c) => (
                    <th scope="col" key={c.key}><ClientBadge client={c} showName={!compact} /></th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {clients.map((row) => (
                  <tr key={row.key}>
                    <th scope="row"><ClientBadge client={row} showName={!compact} /></th>
                    {clients.map((col) => {
                      const n = uses.get(`${row.key}>${col.key}`) || 0;
                      return row.key === col.key ? (
                        <td key={col.key} className="reuse-matrix-self" aria-label="Same client">–</td>
                      ) : (
                        <td
                          key={col.key}
                          className={n ? "has-uses" : undefined}
                          style={n ? { backgroundColor: `color-mix(in srgb, var(--chart-retrieved) ${Math.round(12 + (n / max) * 48)}%, transparent)` } : undefined}
                          title={`${row.name} → ${col.name}: ${formatCount(n)} uses`}
                        >
                          {n ? formatCount(n) : ""}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="reuse-flow-total muted">{formatCount(data.uses)} {Number(data.uses) === 1 ? "use" : "uses"} · {formatCount(data.tasks)} {Number(data.tasks) === 1 ? "task" : "tasks"}</div>
          </div>
        ) : (
          <div className="muted">No cross-client reuse reported yet.</div>
        )
      }
    />
  );
}

export function ReuseSection({ data }: { data: Json }) {
  const hasAdoption = (data.task_adoption?.periods || []).some((p: any) => p.tasks > 0);
  const hasClients = Number(data.cross_client?.clients || 0) >= 2;
  if (!hasAdoption && !hasClients) return null;
  return (
    <Section title="Reuse">
      <div className="reuse-grid">
        <TaskAdoptionCard data={data.task_adoption} />
        <CrossClientCard data={data.cross_client} />
      </div>
    </Section>
  );
}
