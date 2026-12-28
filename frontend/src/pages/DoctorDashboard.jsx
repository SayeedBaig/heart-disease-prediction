import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import {
  LayoutDashboard, Users, Calendar, User, LogOut,
  Bell, Moon, Sun, UserCircle, Menu, ChevronRight, Stethoscope,
  X, Search, FileBarChart, ArrowLeft, TriangleAlert
} from "lucide-react";
import { Button } from "../components/ui/Button";
import { Container } from "../components/ui/Container";
import { Section } from "../components/ui/Section";
import { logoutDoctor } from "../services/doctorService";
import useTimeGreeting from "../hooks/useTimeGreeting";
import DoctorOverview from "../components/doctor/DoctorOverview";

export default function DoctorDashboard({ doctor, onNavigate, onLogout, children, activeTab = "hub" }) {
  const greeting = useTimeGreeting();
  const navigate = useNavigate();
  const currentDoctor = doctor || JSON.parse(localStorage.getItem("cardio-doctor") || "{}");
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
    if (onNavigate) {
      onNavigate(key);
    } else if (route) {
      navigate(route);
    }
  };

  const handleLogoutAction = async () => {
    if (onLogout) {
      await onLogout();
    } else {
      await logoutDoctor();
      navigate("/doctor/login");
    }
  };

  const doctorNameRaw = currentDoctor.full_name || currentDoctor.name || "Doctor";
  const doctorName = doctorNameRaw.replace(/^Dr\.\s*/i, "");
  const specialization = currentDoctor.specialization || "Cardiology";

  const navItems = [
    { name: "Overview", icon: LayoutDashboard, key: "hub", action: () => handleAction("hub", "/doctor/dashboard") },
    { name: "Patient Registry", icon: Users, key: "patients", action: () => handleAction("patients", "/doctor/patients") },
    { name: "Consultations", icon: Calendar, key: "appointments", action: () => handleAction("appointments", "/doctor/appointments") },
    { name: "AI Reports", icon: FileBarChart, key: "reports", action: () => handleAction("reports", "/doctor/reports") },
    { name: "Profile Settings", icon: User, key: "profile", action: () => handleAction("profile", "/doctor/profile") },
  ];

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
        className={`fixed md:relative z-50 w-[280px] h-full bg-background border-r border-border flex flex-col transition-transform duration-300 ease-in-out md:translate-x-0 ${sidebarOpen ? "translate-x-0" : "-translate-x-full"}`}
      >
        <div className="h-16 flex items-center px-6 border-b border-border">
          <div className="flex items-center gap-2 text-primary">
            <div className="h-8 w-8 rounded-lg bg-primary text-primary-foreground flex items-center justify-center shadow-sm">
              <Stethoscope className="h-5 w-5" />
            </div>
            <span className="font-extrabold text-lg tracking-tight text-foreground">CardioAI Pro</span>
          </div>
          <button onClick={() => setSidebarOpen(false)} className="md:hidden ml-auto text-muted-foreground hover:text-foreground">
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto py-6 px-4 space-y-1">
          <div className="text-xs font-bold text-muted-foreground uppercase tracking-wider mb-4 px-2">Clinical Workspace</div>
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.key || (activeTab === "dashboard" && item.key === "hub");
            return (
              <button
                key={item.name}
                onClick={item.action}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium transition-all group cursor-pointer ${
                  isActive 
                    ? "bg-primary text-primary-foreground shadow-md" 
                    : "text-muted-foreground hover:bg-secondary hover:text-foreground"
                }`}
              >
                <Icon className={`h-5 w-5 ${isActive ? "text-primary-foreground" : "text-muted-foreground group-hover:text-foreground transition-colors"}`} />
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
            <LogOut className="h-5 w-5 text-destructive group-hover:scale-110 transition-transform" />
            Sign Out Session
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
              <span>Clinician Portal</span>
              <ChevronRight className="h-4 w-4 mx-2" />
              <span className="text-foreground capitalize">{activeTab === "hub" ? "Dashboard" : activeTab}</span>
            </div>
          </div>

          <div className="flex items-center gap-2 md:gap-4">
            <div className="hidden md:flex relative group cursor-text">
              <Search className="h-4 w-4 absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
              <input 
                type="text" 
                placeholder="Search patients (Ctrl+K)" 
                className="h-9 w-64 pl-9 pr-4 rounded-full bg-secondary/50 border border-border text-sm focus:outline-none focus:ring-2 focus:ring-primary/20 transition-all"
              />
            </div>
            
            <Button variant="ghost" size="icon" className="h-9 w-9 rounded-full text-muted-foreground cursor-pointer relative">
              <Bell className="h-4 w-4" />
              <span className="absolute top-1 right-1 h-2 w-2 rounded-full bg-destructive border border-background"></span>
            </Button>
            <Button variant="ghost" size="icon" onClick={toggleTheme} className="h-9 w-9 rounded-full text-muted-foreground cursor-pointer">
              {theme === "light" ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
            </Button>
            <div className="flex items-center gap-3 ml-2 pl-4 border-l border-border">
              <div className="hidden sm:block text-sm font-semibold text-foreground text-right leading-tight">
                Dr. {doctorName.split(" ")[0]}
                <div className="text-[10px] text-muted-foreground font-normal uppercase tracking-wider">{specialization}</div>
              </div>
              <button 
                onClick={() => handleAction("profile", "/doctor/profile")}
                className="h-9 w-9 rounded-full bg-primary/10 flex items-center justify-center border border-primary/20 text-primary cursor-pointer hover:bg-primary/20 transition-colors"
              >
                <UserCircle className="h-5 w-5" />
              </button>
            </div>
          </div>
        </header>

        {/* Scrollable Content Area */}
        <main className="flex-1 overflow-auto bg-background">
          {children ? (
            <div className="mx-auto w-full max-w-[1600px] px-4 py-6 md:px-8">{children}</div>
          ) : (
            <Section noPadding className="py-6 lg:py-8">
              <Container className="max-w-7xl space-y-8">
                
                <div className="space-y-6">
                  <div className="rounded-2xl bg-gradient-to-r from-primary to-blue-700 p-6 md:p-8 text-primary-foreground shadow-lg">
                    <h1 className="text-3xl md:text-4xl font-bold">{greeting}, Dr. {doctorName}</h1>
                    <p className="mt-2 text-sm">Your clinical workspace overview.</p>
                  </div>
                  <DoctorOverview onNavigate={(key) => handleAction(key, key === "patients" ? "/doctor/patients" : "/doctor/appointments")} />
                </div>
              </Container>
            </Section>
          )}
        </main>
      </div>
    </div>
  );
}
