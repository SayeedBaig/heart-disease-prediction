import { Link } from "react-router-dom";
import { AppLayout } from "../components/ui/AppLayout";
import { Container } from "../components/ui/Container";

const pages = {
  privacy: {
    title: "Privacy Policy",
    intro: "This policy describes how information is handled when you use the CardioAI demonstration.",
    sections: [
      {
        title: "Information you provide",
        text: "The platform may process account details, health information, uploaded ECG or echocardiogram files, and questions you submit to the AI assistant. Predictions and reports may be stored in the application database.",
      },
      {
        title: "How information is used",
        text: "Information is used to provide portal features, generate screening results, display reports, and respond to assistant questions. When available, the assistant may use your current session’s report to answer questions about it.",
      },
      {
        title: "External AI processing",
        text: "Assistant prompts and relevant context may be sent to the configured AI provider to generate a response. Use sample or anonymized data for this demo and avoid submitting sensitive personal information.",
      },
      {
        title: "Your choices",
        text: "You can choose what to enter or upload and sign out of your session when finished. Contact the project maintainer for questions about stored data or deletion requests.",
      },
    ],
  },
  terms: {
    title: "Terms of Service",
    intro: "These terms describe the intended use of the CardioAI demonstration.",
    sections: [
      {
        title: "Educational use only",
        text: "CardioAI is a project demonstration and is not certified for clinical use. Screening results, simulations, and assistant responses can be inaccurate and must not be used to diagnose or treat a condition.",
      },
      {
        title: "Medical decisions",
        text: "Consult a qualified healthcare professional for medical advice. If you think you may be experiencing a medical emergency, contact your local emergency services immediately.",
      },
      {
        title: "Responsible use",
        text: "Use the platform lawfully and only submit information you have permission to use. Do not misuse the service, disrupt its operation, or attempt to access another person’s records.",
      },
      {
        title: "Availability and limitations",
        text: "The demo may change or be unavailable, and its outputs are provided for exploration. Independently verify any information before relying on it.",
      },
    ],
  },
};

export default function LegalPage({ type }) {
  const page = pages[type];
  return (
    <AppLayout className="bg-background">
      <Container className="py-12 md:py-20">
        <article className="mx-auto max-w-3xl space-y-8">
          <Link to="/" className="text-sm font-medium text-primary hover:underline">Back to home</Link>
          <div className="space-y-3">
            <h1 className="text-4xl font-bold tracking-tight text-foreground">{page.title}</h1>
            <p className="text-lg text-muted-foreground">{page.intro}</p>
          </div>
          {page.sections.map((section) => (
            <section key={section.title} className="space-y-2">
              <h2 className="text-xl font-semibold text-foreground">{section.title}</h2>
              <p className="leading-relaxed text-muted-foreground">{section.text}</p>
            </section>
          ))}
          <Link to={type === "privacy" ? "/terms-of-service" : "/privacy-policy"} className="inline-block text-sm font-medium text-primary hover:underline">
            {type === "privacy" ? "Read Terms of Service" : "Read Privacy Policy"}
          </Link>
        </article>
      </Container>
    </AppLayout>
  );
}
