import { useState } from "react";
import { ChevronDown, HeartPulse } from "lucide-react";
import { Card, CardHeader, CardTitle, CardContent } from "../ui/Card";
import { Button } from "../ui/Button";

export default function PredictionList({ patientId, predictions, loading, error }) {
  const [showAll, setShowAll] = useState(false);
  const [expandedId, setExpandedId] = useState(null);

  const visible = showAll ? predictions : predictions.slice(0, 2);

  return (
    <Card className="border-border bg-background shadow-sm">
      <CardHeader className="flex flex-row items-center justify-between pb-2">
        <CardTitle className="text-lg font-bold">Recent Predictions</CardTitle>
        {predictions.length > 2 && (
          <Button variant="ghost" size="sm" onClick={() => setShowAll(!showAll)} className="text-xs text-primary h-8">
            {showAll ? "Show Recent" : "View All"}
          </Button>
        )}
      </CardHeader>
      <CardContent>
        {!patientId && <p className="py-4 text-sm text-muted-foreground">Sign in to view your predictions.</p>}
        {patientId && loading && <p className="py-4 text-sm text-muted-foreground">Loading your predictions…</p>}
        {patientId && !loading && error && <p role="alert" className="py-4 text-sm text-destructive">{error}</p>}
        {patientId && !loading && !error && predictions.length === 0 && (
          <p className="py-4 text-sm text-muted-foreground">No recent predictions.</p>
        )}
        {patientId && !loading && !error && (
          <div className="space-y-3 mt-2">
            {visible.map((prediction) => {
              const id = prediction.prediction_id;
              const expanded = expandedId === id;
              const date = prediction.created_at ? new Date(prediction.created_at).toLocaleDateString() : "Date unavailable";
              return (
                <div key={id} className="rounded-xl border border-border bg-secondary/30 overflow-hidden">
                  <button type="button" aria-expanded={expanded} onClick={() => setExpandedId(expanded ? null : id)}
                    className="flex w-full items-center justify-between gap-3 p-4 text-left hover:bg-secondary/50 cursor-pointer">
                    <span className="flex items-center gap-4">
                      <span className="rounded-xl bg-blue-500/10 p-2.5 text-blue-500"><HeartPulse className="h-5 w-5" /></span>
                      <span><span className="block text-sm font-semibold text-foreground">Prediction {id}</span>
                        <span className="block text-xs text-muted-foreground">{date}</span></span>
                    </span>
                    <span className="flex items-center gap-3">
                      <span className="text-xs font-semibold text-foreground">{prediction.risk_level || "Unknown"} Risk</span>
                      <ChevronDown className={`h-4 w-4 text-muted-foreground transition-transform ${expanded ? "rotate-180" : ""}`} />
                    </span>
                  </button>
                  {expanded && (
                    <dl className="grid grid-cols-2 gap-3 border-t border-border p-4 text-sm">
                      {[["Risk percentage", prediction.risk_percentage == null ? "Unavailable" : `${prediction.risk_percentage}%`],
                        ["Clinical", prediction.clinical_level], ["ECG", prediction.ecg_level], ["Echo", prediction.echo_level]].map(([label, value]) => (
                        <div key={label}><dt className="text-xs text-muted-foreground">{label}</dt>
                          <dd className="font-medium text-foreground">{value ?? "Unavailable"}</dd></div>
                      ))}
                    </dl>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
