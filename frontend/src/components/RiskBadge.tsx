import { AlertOctagon, AlertTriangle, CheckCircle2, HelpCircle, ShieldAlert } from 'lucide-react';
import type { RiskLevel } from '../types';

const LABELS: Record<RiskLevel, string> = {
  LOW: 'LOW RISK',
  MODERATE: 'MODERATE RISK',
  HIGH: 'HIGH RISK',
  CRITICAL: 'CRITICAL RISK',
  INSUFFICIENT_DATA: 'INSUFFICIENT DATA',
};

export function RiskBadge({ level, size = 'md' }: { level: RiskLevel; size?: 'sm' | 'md' | 'lg' }) {
  const Icon =
    level === 'LOW'
      ? CheckCircle2
      : level === 'MODERATE'
        ? AlertTriangle
        : level === 'HIGH'
          ? ShieldAlert
          : level === 'CRITICAL'
            ? AlertOctagon
            : HelpCircle;

  const iconSize = size === 'sm' ? 13 : size === 'lg' ? 18 : 15;
  const padding = size === 'lg' ? '0.35rem 0.85rem' : undefined;
  const fontSize = size === 'lg' ? '0.88rem' : undefined;

  return (
    <span className={`badge badge-risk-${level}`} style={{ padding, fontSize }}>
      <Icon size={iconSize} aria-hidden="true" />
      <span>{LABELS[level]}</span>
    </span>
  );
}
