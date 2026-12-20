import { useCallback, useEffect, useState } from 'react';
import { Building2, ClipboardCheck, RefreshCw } from 'lucide-react';
import type { InfrastructureRecommendation } from '../types';
import { fetchInfrastructureRecommendations } from '../lib/api';

interface AuthorityDashboardViewProps {
  backendOnline: boolean;
}

export function AuthorityDashboardView({ backendOnline }: AuthorityDashboardViewProps) {
  const [recs, setRecs] = useState<InfrastructureRecommendation[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!backendOnline) {
      setRecs([]);
      setError('Backend API is offline. Start FastAPI to generate evidence-linked recommendations.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      setRecs(await fetchInfrastructureRecommendations());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load recommendations.');
    } finally {
      setLoading(false);
    }
  }, [backendOnline]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
      <div className="section-header">
        <div>
          <h2>Road Authority Infrastructure Intelligence</h2>
          <p>
            Evidence-linked maintenance and sight-line suggestions derived strictly from stored Road Hazard Memory records. All suggestions require qualified human engineering verification.
          </p>
        </div>
        <button type="button" className="btn" onClick={() => void load()} disabled={loading}>
          <RefreshCw size={15} aria-hidden="true" /> Refresh
        </button>
      </div>

      {error && (
        <div className="banner banner-caution" role="alert">
          {error}
        </div>
      )}

      {recs.length === 0 ? (
        <section className="card card-lavender">
          <h3 className="card-title">
            <Building2 size={15} aria-hidden="true" /> No Recommendations Yet
          </h3>
          <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--ink-secondary)' }}>
            SIGHTLINE does not fabricate road-authority tickets or accident blackspots. Once real hazard observations are logged (and optionally verified) in the Hazard Map database, clustered infrastructure recommendations appear here automatically with linked evidence IDs.
          </p>
        </section>
      ) : (
        <div className="two-col-grid">
          {recs.map((rec) => (
            <article key={rec.id} className="card" style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
              <div className="card-header-row" style={{ marginBottom: 0 }}>
                <span className="badge badge-lavender">{rec.action_type}</span>
                <span
                  className={`badge ${
                    rec.priority === 'high'
                      ? 'badge-risk-HIGH'
                      : rec.priority === 'medium'
                        ? 'badge-risk-MODERATE'
                        : 'badge-risk-LOW'
                  }`}
                >
                  {rec.priority.toUpperCase()} PRIORITY
                </span>
              </div>
              <h3 style={{ margin: 0, fontSize: '1rem' }}>{rec.title}</h3>
              <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--ink-secondary)' }}>{rec.rationale}</p>
              <div className="mono" style={{ fontSize: '0.76rem', color: 'var(--ink-muted)' }}>
                Location: {rec.latitude.toFixed(5)}, {rec.longitude.toFixed(5)} · Linked hazards:{' '}
                {rec.linked_hazard_ids.map((id) => `#${id}`).join(', ')}
              </div>
              <div style={{ fontSize: '0.76rem', color: 'var(--ink-muted)', display: 'flex', alignItems: 'center', gap: '0.35rem', marginTop: '0.2rem' }}>
                <ClipboardCheck size={14} aria-hidden="true" />
                {rec.disclaimer}
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
