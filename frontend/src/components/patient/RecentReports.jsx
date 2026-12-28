import { useState } from "react";
import { FileText } from "lucide-react";
import { Card, CardHeader, CardTitle, CardContent } from "../ui/Card";
import { Button } from "../ui/Button";
import { viewPatientReportPdf } from "../../services/portalService";

export default function RecentReports({ patientId, predictions, loading, error, onViewAll }) {
  const [openError, setOpenError] = useState("");
  return (
    <Card className="border-border bg-background shadow-sm">
      <CardHeader className="flex flex-row items-center justify-between pb-2">
        <CardTitle className="text-lg font-bold">Recent Reports</CardTitle>
        {!loading && !error && predictions.length > 0 && (
          <Button variant="ghost" size="sm" onClick={onViewAll} className="text-xs text-primary h-8">View All</Button>
        )}
      </CardHeader>
      <CardContent>
        {!patientId && <p className="py-4 text-sm text-muted-foreground">Sign in to view your reports.</p>}
        {patientId && loading && <p className="py-4 text-sm text-muted-foreground">Loading your reports…</p>}
        {patientId && !loading && error && <p role="alert" className="py-4 text-sm text-destructive">{error}</p>}
        {patientId && !loading && !error && predictions.length === 0 && (
          <p className="py-4 text-sm text-muted-foreground">No reports generated.</p>
        )}
        {patientId && !loading && !error && predictions.length > 0 && (
          <div className="space-y-2 mt-2">
            {predictions.slice(0, 2).map((prediction) => (
              <button key={prediction.prediction_id} type="button" className="flex w-full items-center gap-3 p-3 rounded-lg text-left hover:bg-secondary/50 cursor-pointer"
                onClick={() => {
                  setOpenError("");
                  viewPatientReportPdf(prediction.prediction_id).catch(() => setOpenError("Unable to open this report."));
                }}>
                <span className="rounded-lg bg-secondary p-2 text-muted-foreground"><FileText className="h-4 w-4" /></span>
                <span><span className="block text-sm font-medium text-foreground">Health report</span>
                  <span className="block text-xs text-muted-foreground">Prediction {prediction.prediction_id} · {prediction.created_at ? new Date(prediction.created_at).toLocaleDateString() : "Date unavailable"}</span>
                </span>
              </button>
            ))}
          </div>
        )}
        {openError && <p role="alert" className="text-sm text-destructive">{openError}</p>}
      </CardContent>
    </Card>
  );
}
