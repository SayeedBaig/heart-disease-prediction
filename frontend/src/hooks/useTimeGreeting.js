import { useEffect, useState } from "react";

export function getTimeGreeting(date = new Date()) {
  const hour = date.getHours();
  if (hour < 12) return "Good morning";
  if (hour < 17) return "Good afternoon";
  return "Good evening";
}

export default function useTimeGreeting() {
  const [greeting, setGreeting] = useState(() => getTimeGreeting());

  useEffect(() => {
    const updateGreeting = () => setGreeting(getTimeGreeting());
    const timer = window.setInterval(updateGreeting, 30000);
    window.addEventListener("focus", updateGreeting);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", updateGreeting);
    };
  }, []);

  return greeting;
}
