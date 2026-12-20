import { Building2, Cpu, Landmark, Route } from 'lucide-react';

const POLICY_INSTITUTIONS = [
  {
    code: 'MoRTH',
    name: 'Ministry of Road Transport and Highways (MoRTH)',
    role: 'National policy direction for road safety engineering, speed management guidelines, and highway modernization priorities across India.',
    icon: Landmark,
  },
  {
    code: 'NHAI',
    name: 'National Highways Authority of India (NHAI)',
    role: 'Development, maintenance, and operational safety management of India’s national highway corridors and blackspot remediation efforts.',
    icon: Route,
  },
  {
    code: 'MeitY',
    name: 'Ministry of Electronics and Information Technology (MeitY)',
    role: 'National priorities in applied AI, edge computing, digital public infrastructure, and responsible technology innovation.',
    icon: Cpu,
  },
  {
    code: 'TNHD',
    name: 'Tamil Nadu Highways Department',
    role: 'State-level highway planning, rural and ghat road safety audits, signage maintenance, and district corridor management.',
    icon: Building2,
  },
] as const;

/** Compact institutional policy-alignment reference section (no official emblems or implied endorsement). */
export function PolicyAlignmentSection() {
  return (
    <section
      className="card policy-section"
      aria-labelledby="policy-alignment-heading"
    >
      <div className="card-header-row" style={{ marginBottom: '0.65rem' }}>
        <div>
          <h3 id="policy-alignment-heading" className="card-title" style={{ margin: 0 }}>
            INDIAN ROAD SAFETY &amp; POLICY ALIGNMENT
          </h3>
          <p className="field-hint" style={{ margin: '0.15rem 0 0' }}>
            Sector and policy reference context only — not official integrations or endorsements.
          </p>
        </div>
        <span className="badge badge-blue">Reference Only</span>
      </div>

      <div className="policy-grid">
        {POLICY_INSTITUTIONS.map((inst) => {
          const Icon = inst.icon;
          return (
            <article key={inst.code} className="policy-card">
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.3rem' }}>
                <span className="policy-icon-wrap" aria-hidden="true">
                  <Icon size={14} />
                </span>
                <span className="mono" style={{ fontSize: '0.72rem', fontWeight: 700, color: 'var(--accent-cyan-ink)' }}>
                  {inst.code}
                </span>
              </div>
              <h4 style={{ margin: '0 0 0.25rem', fontSize: '0.84rem', fontWeight: 600, color: 'var(--ink-primary)', lineHeight: 1.3 }}>
                {inst.name}
              </h4>
              <p style={{ margin: 0, fontSize: '0.76rem', color: 'var(--ink-muted)', lineHeight: 1.45 }}>
                {inst.role}
              </p>
            </article>
          );
        })}
      </div>

      <p className="policy-disclaimer">
        MARGA AI is an independent innovation project designed with reference to India&apos;s broader road-safety and digital technology priorities. No government affiliation or endorsement is implied.
      </p>
    </section>
  );
}
