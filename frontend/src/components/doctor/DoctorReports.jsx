import { useEffect, useState } from "react";
import { Download, Mail, Printer } from "lucide-react";
import { Button } from "../ui/Button";
import { Card, CardContent, CardHeader, CardTitle } from "../ui/Card";
import { downloadDoctorReport, emailDoctorReport, getAllPatients, getDoctorReport } from "../../services/doctorService";

function ageAtToday(dob) {
  if (!dob) return null;
  const birth = new Date(`${dob}T12:00:00`);
  if (Number.isNaN(birth.getTime())) return null;
  const now = new Date();
  let age = now.getFullYear() - birth.getFullYear();
  if (now.getMonth() < birth.getMonth() || (now.getMonth() === birth.getMonth() && now.getDate() < birth.getDate())) age--;
  return age >= 0 ? age : null;
}

export default function DoctorReports() {
  const [patients, setPatients] = useState(null);
  const [selected, setSelected] = useState("");
  const [report, setReport] = useState(null);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    let active = true;
    getAllPatients().then(async (items) => {
      if (!active) return;
      const available = items.filter((p) => p.latest_prediction);
      setPatients(available);
      if (!available.length) return;
      const id = available[0].latest_prediction.prediction_id;
      setSelected(String(id));
      setLoading(true);
      try {
        const result = await getDoctorReport(id);
        if (active) setReport(result);
      } catch {
        if (active) setMessage("Unable to load this report.");
      } finally {
        if (active) setLoading(false);
      }
    })
      .catch(() => { if (active) { setPatients([]); setMessage("Unable to load reports."); } });
    return () => { active = false; };
  }, []);

  async function runAction(action) {
    setMessage("");
    try { await action(Number(selected)); }
    catch { setMessage("Unable to complete this report action."); }
  }

  const patient = report?.patient;
  const prediction = report?.final_prediction;
  return <div className="mx-auto max-w-5xl space-y-6">
    <div className="space-y-2 border-b border-border pb-5">
      <p className="text-xs font-bold uppercase tracking-wider text-primary">Diagnostic Summary</p>
      <h1 className="text-2xl font-bold text-foreground">Medical Reports</h1>
      {patients && !patients.length && <p className="text-sm text-muted-foreground">No patient reports available.</p>}
    </div>
    {message && <p role="alert" className="text-sm text-muted-foreground">{message}</p>}
    {loading && <p className="text-sm text-muted-foreground">Loading report…</p>}
    {report && <>
      <div className="flex flex-wrap gap-2 print:hidden">
        <Button onClick={() => runAction(downloadDoctorReport)}><Download className="mr-2 h-4 w-4" /> Download PDF</Button>
        <Button variant="outline" onClick={() => runAction(emailDoctorReport)}><Mail className="mr-2 h-4 w-4" /> Email report</Button>
        <Button variant="outline" onClick={() => window.print()}><Printer className="mr-2 h-4 w-4" /> Print</Button>
      </div>
      <Card className="border-border"><CardHeader><CardTitle className="text-xl">CardioAI Medical Report</CardTitle><p className="text-sm text-muted-foreground">Prediction {selected}</p></CardHeader>
        <CardContent className="space-y-6">
          <section><h2 className="mb-3 font-semibold text-primary">Patient details</h2>
            <dl className="grid grid-cols-1 gap-4 rounded-xl bg-secondary/40 p-4 sm:grid-cols-2 lg:grid-cols-4">
              {[["Full name", patient?.full_name], ["Patient ID", patient?.patient_id], ["Age", ageAtToday(patient?.date_of_birth)], ["Date of birth", patient?.date_of_birth], ["Gender", patient?.gender]].map(([label, value]) =>
                <div key={label}><dt className="text-xs text-muted-foreground">{label}</dt><dd className="font-semibold text-foreground">{value ?? "Unavailable"}</dd></div>)}
            </dl>
          </section>
          <section><h2 className="mb-3 font-semibold text-primary">Prediction & risk analysis</h2>
            <div className="flex flex-wrap items-center gap-4 rounded-xl border border-border p-4">
              <strong className="text-2xl text-primary">{prediction?.risk_percentage == null ? "—" : `${prediction.risk_percentage}%`}</strong>
              <span className="font-semibold text-foreground">{prediction?.final_level || "Unknown"} risk</span>
            </div>
          </section>
          <section><h2 className="mb-2 font-semibold text-primary">Screening results</h2>
            <div className="grid gap-3 sm:grid-cols-3">{[["Clinical", report.clinical_analysis], ["ECG", report.ecg_analysis], ["Echo", report.echo_analysis]].map(([label, value]) =>
              <div key={label} className="rounded-lg border border-border p-3"><p className="text-xs text-muted-foreground">{label}</p><p className="font-semibold">{value?.level || "Unavailable"}</p></div>)}
            </div>
          </section>
          {report.medical_explanation?.summary && <section><h2 className="font-semibold text-primary">Medical explanation</h2><p className="mt-2 text-sm text-muted-foreground">{report.medical_explanation.summary}</p></section>}
        </CardContent>
      </Card>
    </>}
  </div>;
}
