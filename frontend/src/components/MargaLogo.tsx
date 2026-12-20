interface MargaLogoProps {
  size?: number;
}

/** Original MARGA AI emblem representing highway perspective, AI vision arcs & protective shield. */
export function MargaLogo({ size = 38 }: MargaLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
      style={{ flexShrink: 0, display: 'block', borderRadius: 10 }}
    >
      <defs>
        <linearGradient id="marga-logo-bg" x1="4" y1="4" x2="60" y2="60" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#0f172a" />
          <stop offset="58%" stopColor="#1e40af" />
          <stop offset="100%" stopColor="#0891b2" />
        </linearGradient>
        <linearGradient id="marga-logo-lane" x1="32" y1="22" x2="32" y2="50" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#67e8f9" />
          <stop offset="100%" stopColor="#e2e8f0" />
        </linearGradient>
      </defs>
      <rect width="64" height="64" rx="14" fill="url(#marga-logo-bg)" />
      <path
        d="M32 9.5L49.5 16.2V30.8C49.5 42 41.8 50.1 32 54.5C22.2 50.1 14.5 42 14.5 30.8V16.2L32 9.5Z"
        stroke="#cbd5e1"
        strokeOpacity="0.5"
        strokeWidth="2"
        fill="#0f172a"
        fillOpacity="0.35"
      />
      <path d="M21 47L29.2 24" stroke="url(#marga-logo-lane)" strokeWidth="3.2" strokeLinecap="round" />
      <path d="M43 47L34.8 24" stroke="url(#marga-logo-lane)" strokeWidth="3.2" strokeLinecap="round" />
      <path d="M32 46V39M32 34V29" stroke="#67e8f9" strokeWidth="2.2" strokeLinecap="round" />
      <path
        d="M23.5 23.5C25.9 20.6 28.8 19.2 32 19.2C35.2 19.2 38.1 20.6 40.5 23.5"
        stroke="#22d3ee"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <circle cx="32" cy="23.5" r="3" fill="#22d3ee" />
    </svg>
  );
}
