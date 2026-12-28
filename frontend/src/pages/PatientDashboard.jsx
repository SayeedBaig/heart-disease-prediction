import { useState, useEffect } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import {
  LayoutDashboard, HeartPulse, Activity, Bot, FileText, Calendar,
  Settings, LogOut, Bell, Moon, Sun, UserCircle, Menu, ChevronRight,
  Stethoscope, Clock, CheckCircle2, PlayCircle, X, ArrowLeft, TriangleAlert
} from "lucide-react";
import { Card, CardHeader, CardTitle, CardContent } from "../components/ui/Card";
import { Button } from "../components/ui/Button";
import { Grid } from "../components/ui/Grid";
import { Container } from "../components/ui/Container";
import { Section } from "../components/ui/Section";
import { EmptyState } from "../components/ui/EmptyState";
import { endChatSession } from "../services/portalService";
import useTimeGreeting from "../hooks/useTimeGreeting";
import PredictionList from "../components/patient/PredictionList";
import RecentReports from "../components/patient/RecentReports";
import usePatientHistory from "../hooks/usePatientHistory";
import DashboardUpdates from "../components/patient/DashboardUpdates";

export default function PatientDashboard({ onNavigate, onLogout, children, activeTab = "hub" }) {
  const greeting = useTimeGreeting();
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const patient = JSON.parse(localStorage.getItem("cardio-patient") || "{}");
  const history = usePatientHistory(patient.patient_id, pathname);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  
  // Theme management
  const [theme, setTheme] = useState(() => {
    if (typeof window !== "undefined") return localStorage.getItem("theme") || "light";
    return "light";
  });

  useEffect(() => {
    if (theme === "dark") document.documentElement.classList.add("dark");
    else document.documentElement.classList.remove("dark");
    localStorage.setItem("theme", theme);
  }, [theme]);

  const toggleTheme = () => setTheme(prev => prev === "light" ? "dark" : "light");

  const handleAction = (key, route) => {
    setSidebarOpen(false);
    if (key === "assistant") {
      window.dispatchEvent(new Event("open-chatbot"));
      return;
    }
    if (onNavigate) onNavigate(key);
    if (route) navigate(route);
  };

  const handleLogoutAction = async () => {
    if (onLogout) onLogout();
    else {
      await endChatSession();
      localStorage.removeItem("access_token");
      localStorage.removeItem("cardio-patient");
      navigate("/");
    }
  };

  const navItems = [
    { name: "Dashboard", icon: LayoutDashboard, key: "hub", action: () => handleAction("hub", "/patient/dashboard") },
    { name: "Heart Prediction", icon: HeartPulse, key: "intake", action: () => handleAction("intake", "/patient/intake") },
    { name: "Digital Twin", icon: Activity, key: "twin", action: () => handleAction("twin", "/patient/digital-twin") },
    { name: "AI Assistant", icon: Bot, key: "assistant", action: () => handleAction("assistant") },
    { name: "Reports", icon: FileText, key: "report", action: () => handleAction("report", "/patient/reports") },
    { name: "Appointments", icon: Calendar, key: "appointment", action: () => handleAction("appointment", "/patient/appointments") },
    { name: "Settings", icon: Settings, key: "profile", action: () => handleAction("profile", "/patient/profile") },
  ];

  // Mock data for dashboard
  const stats = [
    { title: "Total Predictions", value: history.loading || history.error ? "—" : history.predictions.length, icon: HeartPulse, color: "text-blue-500", bg: "bg-blue-500/10" },
    { title: "Current Risk", value: history.predictions[0]?.risk_level || "—", icon: CheckCircle2, color: "text-success", bg: "bg-success/10" },
    { title: "Reports Available", value: history.loading || history.error ? "—" : history.predictions.length, icon: FileText, color: "text-purple-500", bg: "bg-purple-500/10" },
    { title: "Digital Twin", value: "Active", icon: Activity, color: "text-warning", bg: "bg-warning/10" }
  ];

  const [isLoading, setIsLoading] = useState(true);
  useEffect(() => {
    // Simulate loading state for skeleton demonstration
    const timer = setTimeout(() => setIsLoading(false), 800);
    return () => clearTimeout(timer);
  }, []);

  const DashboardSkeleton = () => (
    <div className="space-y-8 animate-pulse">
      <div className="h-48 rounded-2xl bg-secondary w-full"></div>
      <Grid cols={1} sm={2} lg={4} gap={4}>
        {[1, 2, 3, 4].map(i => (
          <div key={i} className="h-28 rounded-xl bg-secondary"></div>
        ))}
      </Grid>
      <div className="h-10 w-48 rounded-md bg-secondary"></div>
      <Grid cols={1} lg={3} gap={6}>
        <div className="lg:col-span-2 space-y-6">
          <div className="h-80 rounded-xl bg-secondary"></div>
          <div className="h-64 rounded-xl bg-secondary"></div>
        </div>
        <div className="space-y-6">
          <div className="h-56 rounded-xl bg-secondary"></div>
          <div className="h-48 rounded-xl bg-secondary"></div>
          <div className="h-64 rounded-xl bg-secondary"></div>
        </div>
      </Grid>
    </div>
  );

  return (
    <div className="flex h-screen bg-secondary/30 overflow-hidden font-sans text-foreground">
      {/* Mobile Sidebar Overlay */}
      <AnimatePresence>
        {sidebarOpen && (
          <motion.div 
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            onClick={() => setSidebarOpen(false)}
            className="fixed inset-0 bg-background/80 backdrop-blur-sm z-40 md:hidden"
          />
        )}
      </AnimatePresence>

      {/* Fixed Collapsible Left Sidebar */}
      <motion.aside 
        className={`fixed md:relative z-50 w-[260px] h-full bg-background border-r border-border flex flex-col transition-transform duration-300 ease-in-out md:translate-x-0 ${sidebarOpen ? "translate-x-0" : "-translate-x-full"}`}
      >
        <div className="h-16 flex items-center px-6 border-b border-border">
          <div className="flex items-center gap-2 text-primary">
            <div className="h-8 w-8 rounded-lg bg-primary/10 border border-primary/20 text-primary flex items-center justify-center shadow-sm">
              <Stethoscope className="h-5 w-5" />
            </div>
            <span className="font-bold text-lg tracking-tight text-foreground">CardioAI</span>
          </div>
          <button onClick={() => setSidebarOpen(false)} className="md:hidden ml-auto text-muted-foreground hover:text-foreground">
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto py-6 px-4 space-y-1">
          <div className="text-xs font-bold text-muted-foreground uppercase tracking-wider mb-4 px-2">Main Menu</div>
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.key;
            return (
              <button
                key={item.name}
                onClick={item.action}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium transition-all group cursor-pointer ${
                  isActive 
                    ? "bg-primary/10 text-primary font-semibold" 
                    : "text-muted-foreground hover:bg-secondary hover:text-foreground"
                }`}
              >
                <Icon className={`h-4 w-4 ${isActive ? "text-primary" : "text-muted-foreground group-hover:text-foreground transition-colors"}`} />
                {item.name}
              </button>
            );
          })}
        </div>

        <div className="p-4 border-t border-border">
          <div className="mb-3 flex items-start gap-2 px-3 text-xs leading-relaxed text-muted-foreground">
            <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0" />
            <p>Demo only. Verify predictions with a qualified healthcare professional.</p>
          </div>
          <button
            onClick={handleLogoutAction}
            className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium text-destructive hover:bg-destructive/10 transition-colors cursor-pointer group"
          >
            <LogOut className="h-4 w-4 text-destructive group-hover:scale-110 transition-transform" />
            Logout
          </button>
        </div>
      </motion.aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Sticky Top Header */}
        <header className="h-16 bg-background/80 backdrop-blur-md sticky top-0 border-b border-border flex items-center justify-between px-4 md:px-8 z-30">
          <div className="flex items-center gap-4">
            <button 
              onClick={() => setSidebarOpen(true)}
              className="md:hidden p-2 rounded-lg text-muted-foreground hover:bg-secondary transition-colors"
            >
              <Menu className="h-5 w-5" />
            </button>
            
            <button
              onClick={() => navigate(-1)}
              className="hidden md:flex items-center gap-1 text-sm font-medium text-muted-foreground hover:text-foreground transition-colors mr-2 cursor-pointer"
            >
              <ArrowLeft className="h-4 w-4" /> Back
            </button>
            <div className="hidden md:flex items-center text-sm font-medium text-muted-foreground border-l border-border pl-4">
              <span>Patient Portal</span>
              <ChevronRight className="h-4 w-4 mx-2" />
              <span className="text-foreground capitalize">{activeTab === "hub" ? "Dashboard" : activeTab === "intake" ? "Prediction" : activeTab}</span>
            </div>
          </div>

          <div className="flex items-center gap-2 md:gap-4">
            <Button variant="ghost" size="icon" className="h-9 w-9 rounded-full text-muted-foreground cursor-pointer">
              <Bell className="h-4 w-4" />
            </Button>
            <Button variant="ghost" size="icon" onClick={toggleTheme} className="h-9 w-9 rounded-full text-muted-foreground cursor-pointer">
              {theme === "light" ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
            </Button>
            <div className="flex items-center gap-3 ml-2 pl-4 border-l border-border">
              <div className="hidden sm:block text-sm font-semibold text-foreground">
                {patient.full_name?.split(" ")[0] || patient.name || "Patient"}
              </div>
              <button 
                onClick={() => handleAction("profile", "/patient/profile")}
                className="h-9 w-9 rounded-full bg-primary/10 flex items-center justify-center border border-primary/20 text-primary cursor-pointer hover:bg-primary/20 transition-colors"
              >
                <UserCircle className="h-5 w-5" />
              </button>
            </div>
          </div>
        </header>

        {/* Scrollable Content Area */}
        <main className="flex-1 overflow-auto bg-background">
          <Section noPadding className="py-6 lg:py-8">
            <Container className="max-w-7xl space-y-8">
              {children ? (
                children
              ) : (
                <>
                  {isLoading ? (
                    <DashboardSkeleton />
                  ) : (
                    <motion.div 
                      initial={{ opacity: 0, y: 20 }} 
                      animate={{ opacity: 1, y: 0 }} 
                      transition={{ duration: 0.5 }}
                      className="space-y-8"
                    >
                      {/* 1. Welcome Banner */}
                    <div className="relative overflow-hidden rounded-2xl bg-primary text-primary-foreground p-8 shadow-xl">
                      <div className="absolute top-0 right-0 p-8 opacity-10 pointer-events-none">
                        <HeartPulse className="w-64 h-64" />
                      </div>
                      <div className="relative z-10 flex flex-col md:flex-row md:items-center justify-between gap-6">
                        <div>
                          <div className="flex items-center gap-2 mb-3">
                            <span className="text-primary-foreground/80 text-sm font-medium">
                              {new Date().toLocaleDateString('en-US', { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' })}
                            </span>
                          </div>
                          <h1 className="text-3xl md:text-4xl font-bold mb-2 tracking-tight">
                            {greeting}, {patient.full_name?.split(" ")[0] || patient.name || "Patient"}
                          </h1>
                          <p className="text-primary-foreground/90 max-w-xl text-sm md:text-base">
                            View your screening history or start a new heart health prediction.
                          </p>
                        </div>
                        <Button 
                          onClick={() => handleAction("intake", "/patient/intake")}
                          className="bg-background text-primary hover:bg-secondary whitespace-nowrap shadow-lg self-start md:self-center cursor-pointer h-12 px-6"
                        >
                          <PlayCircle className="mr-2 h-5 w-5" /> Start Prediction
                        </Button>
                      </div>
                    </div>

                    {/* 2. Statistics Cards */}
                    <Grid cols={1} sm={2} lg={4} gap={4}>
                      {stats.map((stat, i) => (
                        <Card key={i} className="border-border hover:shadow-lg hover:-translate-y-1 transition-all duration-300">
                          <CardContent className="p-6 flex items-center gap-4">
                            <div className={`h-12 w-12 rounded-xl ${stat.bg} flex items-center justify-center shrink-0`}>
                              <stat.icon className={`h-6 w-6 ${stat.color}`} />
                            </div>
                            <div>
                              <p className="text-sm font-medium text-muted-foreground">{stat.title}</p>
                              <h3 className="text-2xl font-bold text-foreground mt-1">{stat.value}</h3>
                            </div>
                          </CardContent>
                        </Card>
                      ))}
                    </Grid>

                    <Grid cols={1} lg={3} gap={6}>
                      {/* Left Column (Predictions & Reports) */}
                      <div className="lg:col-span-2 space-y-6">
                        <PredictionList key={patient.patient_id || "signed-out"} patientId={patient.patient_id} {...history} />

                        <RecentReports key={patient.patient_id || "signed-out"} patientId={patient.patient_id} {...history}
                          onViewAll={() => handleAction("report", "/patient/reports")} />
                      </div>

                      <DashboardUpdates key={patient.patient_id || "signed-out"} patientId={patient.patient_id} history={history}
                        onAppointments={() => handleAction("appointment", "/patient/appointments")} />
                    </Grid>

                  </motion.div>
                  )}
                </>
              )}
            </Container>
          </Section>
        </main>
      </div>
    </div>
  );
}
