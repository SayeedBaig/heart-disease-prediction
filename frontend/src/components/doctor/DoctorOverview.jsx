import { useEffect, useState } from "react";
import { Activity, Calendar, FileText, Users } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "../ui/Card";
import { Button } from "../ui/Button";
import { getApprovedAppointments, getDoctorDashboard, getPendingAppointments } from "../../services/doctorService";

export default function DoctorOverview({ onNavigate }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const [stats, pending, approved] = await Promise.all([getDoctorDashboard(), getPendingAppointments(), getApprovedAppointments()]);
        if (active) { setData({ stats, appointments: [...pending, ...approved] }); setError(false); }
      } catch { if (active) setError(true); }
    };
    load();
    const timer = window.setInterval(load, 60000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  const dateKey = (date) => `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
  const todayAppointments = data?.appointments.filter((item) => item.preferred_date === dateKey(new Date())) || [];
  const stats = [
    ["Total Patients", data?.stats.total_assigned_patients, Users, "text-blue-500"],
    ["Today's Appointments", todayAppointments.length, Calendar, "text-purple-500"],
    ["Patients with Reports", data?.stats.total_reports, FileText, "text-warning"],
    ["High Risk Patients", data?.stats.high_risk_patients, Activity, "text-destructive"],
  ];
  return (
    <div className="space-y-6">
      {error && <p role="alert" className="text-sm text-destructive">Unable to refresh dashboard data.</p>}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {stats.map(([label, value, Icon, color]) => <Card key={label} className="border-border">
          <CardContent className="flex items-center gap-4 p-5">
            <span className={`rounded-xl bg-secondary p-3 ${color}`}><Icon className="h-6 w-6" /></span>
            <div><p className="text-sm text-muted-foreground">{label}</p><p className="text-2xl font-bold text-foreground">{data ? value ?? "—" : "—"}</p></div>
          </CardContent>
        </Card>)}
      </div>
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card className="border-border">
          <CardHeader className="flex flex-row items-center justify-between"><CardTitle>Today's Schedule</CardTitle><Button variant="ghost" onClick={() => onNavigate("appointments")}>View schedule</Button></CardHeader>
          <CardContent className="space-y-3">
            {!data ? <p className="text-sm text-muted-foreground">{error ? "Schedule unavailable." : "Loading schedule…"}</p> : todayAppointments.length ? todayAppointments.map((item) => (
              <div key={item.appointment_id} className="rounded-lg border border-border p-3 text-sm">
                <p className="font-semibold text-foreground">{item.patient_name || item.patient_pid || "Patient"}</p>
                <p className="text-muted-foreground">{item.preferred_time} · {item.status}</p>
              </div>
            )) : <p className="text-sm text-muted-foreground">No appointments today.</p>}
          </CardContent>
        </Card>
        <Card className="border-border">
          <CardHeader className="flex flex-row items-center justify-between"><CardTitle>Patient Registry</CardTitle><Button variant="ghost" onClick={() => onNavigate("patients")}>View patients</Button></CardHeader>
          <CardContent className="space-y-2">
            {!data ? <p className="text-sm text-muted-foreground">{error ? "Registry statistics unavailable." : "Loading registry…"}</p> : <>
              <p className="text-sm text-muted-foreground">Latest assessment risk levels</p>
              {[["Low", data.stats.low_risk_patients], ["Medium", data.stats.medium_risk_patients], ["High", data.stats.high_risk_patients]].map(([label, count]) => (
                <div key={label} className="flex justify-between rounded-lg bg-secondary/40 px-3 py-2 text-sm"><span>{label}</span><strong>{count ?? 0}</strong></div>
              ))}
            </>}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
