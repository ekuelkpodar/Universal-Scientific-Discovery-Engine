import { EPISTEMIC } from "@/lib/status";
import { EPISTEMIC_STATUSES } from "@/lib/types";
import { inputCls, labelCls } from "./ui";

export function StatusFilter({ value, onChange, counts, id }: { value: string; onChange: (v: string) => void; counts: Record<string, number>; id: string }) {
  return (
    <div>
      <label htmlFor={id} className={labelCls}>Epistemic status</label>
      <select id={id} className={inputCls} value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">all</option>
        {EPISTEMIC_STATUSES.map((s) => (
          <option key={s} value={s}>
            {EPISTEMIC[s].label} ({counts[s] ?? 0})
          </option>
        ))}
      </select>
    </div>
  );
}
