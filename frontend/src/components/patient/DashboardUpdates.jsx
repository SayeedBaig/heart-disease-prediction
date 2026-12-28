import { useEffect, useState } from "react";
import { Bot, Calendar, Clock, HeartPulse } from "lucide-react";
import { Card, CardHeader, CardTitle, CardContent } from "../ui/Card";
import { Button } from "../ui/Button";
import { getMyAppointments } from "../../services/portalService";

function formatDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Date unavailable" : date.toLocaleDateString();
}

export default function DashboardUpdates({ patientId, history, onAppointments }) {
  const [appointmentResult, setAppointmentResult] = useState(null);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 60000);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    if (!patientId) return undefined;
    let active = true;
    getMyAppointments()
      .then((items) => { if (active) setAppointmentResult({ items, error: false }); })
      .catch(() => { if (active) setAppointmentResult({ items: [], error: true }); });
    return () => { active = false; };
  }, [patientId]);

  const appointments = appointmentResult?.items || [];
  const scheduledAt = (item) => new Date(`${item.preferred_date}T${item.preferred_time || "00:00:00"}`).getTime();
  const upcoming = appointments
    .filter((item) => ["Pending", "Approved"].includes(item.status) && scheduledAt(item) >= now)
    .sort((a, b) => scheduledAt(a) - scheduledAt(b))[0];
  const latest = history.predictions[0];
  const events = [
    ...history.predictions.map((item) => ({ id: `prediction-${item.prediction_id}`, title: `Prediction ${item.prediction_id} completed`, date: item.created_at, icon: HeartPulse })),
    ...appointments.map((item) => ({ id: `appointment-${item.appointment_id}`, title: "Appointment requested", date: item.created_at, icon: Calendar })),
  ].filter((item) => item.date).sort((a, b) => new Date(b.date) - new Date(a.date)).slice(0, 5);

  return (
    <div className="space-y-6">
      <Card className="border-border shadow-sm">
        <CardHeader className="pb-3">
          <CardTitle className="text-base font-semibold flex items-center gap-2"><Calendar className="h-4 w-4 text-primary" /> Upcoming Appointment</CardTitle>
        </CardHeader>
        <CardContent>
          {!patientId ? <p className="text-sm text-muted-foreground">Sign in to view appointments.</p> : !appointmentResult ? (
            <p className="text-sm text-muted-foreground">Loading appointments…</p>
          ) : appointmentResult.error ? <p role="alert" className="text-sm text-destructive">Unable to load appointments.</p> : upcoming ? (
            <div className="space-y-3 rounded-xl border border-primary/20 bg-primary/5 p-4">
              <p className="font-bold text-sm text-foreground">{upcoming.doctor_name || "Doctor"}</p>
              {upcoming.doctor_specialization && <p className="text-xs text-muted-foreground">{upcoming.doctor_specialization}</p>}
              <p className="flex items-center gap-2 text-sm text-foreground"><Clock className="h-4 w-4" /> {formatDate(`${upcoming.preferred_date}T12:00:00`)} · {upcoming.preferred_time}</p>
              <p className="text-xs text-muted-foreground">Status · {upcoming.status}</p>
              <Button className="w-full" onClick={onAppointments}>View appointments</Button>
            </div>
          ) : (
            <div className="space-y-3"><p className="text-sm text-muted-foreground">No upcoming appointments.</p>
              <Button variant="outline" onClick={onAppointments}>Book appointment</Button></div>
          )}
        </CardContent>
      </Card>

      <Card className="border-border shadow-sm">
        <CardHeader className="pb-2">
          <CardTitle className="text-base font-semibold flex items-center gap-2"><Bot className="h-4 w-4 text-purple-500" /> Health Insight</CardTitle>
        </CardHeader>
        <CardContent>
          <p className="rounded-xl bg-secondary/40 p-4 text-sm text-muted-foreground leading-relaxed">
            {history.loading ? "Loading screening history…" : history.error ? "Screening history is unavailable." : latest ?
              `Your latest screening recorded ${latest.risk_level || "an unspecified"} risk. Discuss the result with a qualified healthcare professional.` :
              "No health insight is available until you complete a screening."}
          </p>
        </CardContent>
      </Card>

      <Card className="border-border shadow-sm">
        <CardHeader className="pb-3"><CardTitle className="text-base font-semibold">Recent Activity</CardTitle></CardHeader>
        <CardContent>
          {history.loading || (patientId && !appointmentResult) ? <p className="text-sm text-muted-foreground">Loading activity…</p> : events.length ? (
            <div className="space-y-4">
              {events.map((event) => <div key={event.id} className="flex items-center gap-3">
                <span className="rounded-full border border-primary/30 p-2 text-primary"><event.icon className="h-3 w-3" /></span>
                <div><p className="text-sm font-medium text-foreground">{event.title}</p><p className="text-xs text-muted-foreground">{formatDate(event.date)}</p></div>
              </div>)}
            </div>
          ) : <p className="text-sm text-muted-foreground">{history.error || appointmentResult?.error ? "Activity could not be loaded." : "No recent activity."}</p>}
        </CardContent>
      </Card>
    </div>
  );
}
