import { Activity, type ReactNode, useEffect, useState } from "react";
import { cn } from "@/lib/utils";
import { Sun, Moon, Monitor, ArrowRight, Github } from "lucide-react";

interface MainLayoutProps {
  /** The reconstruction form. */
  sidebar: ReactNode;
  viewer?: string;
  showViewer: boolean;
  onView: () => void;
  children: ReactNode;
}

type Theme = "light" | "dark" | "system";

function useTheme() {
  const [theme, setTheme] = useState<Theme>(() => {
    if (typeof window === "undefined") return "system";
    return (localStorage.getItem("theme") as Theme) || "system";
  });

  useEffect(() => {
    document.documentElement.style.colorScheme = theme === "system" ? "light dark" : theme;
    localStorage.setItem("theme", theme);
  }, [theme]);

  return { theme, setTheme };
}

function ThemeToggle({ theme, setTheme }: { theme: Theme; setTheme: (t: Theme) => void }) {
  const cycleTheme = () => {
    const next: Theme = theme === "system" ? "light" : theme === "light" ? "dark" : "system";
    setTheme(next);
  };

  const Icon = theme === "light" ? Sun : theme === "dark" ? Moon : Monitor;
  const label = theme === "light" ? "Light" : theme === "dark" ? "Dark" : "System";

  return (
    <button
      onClick={cycleTheme}
      className="theme-toggle"
      title={`Theme: ${label}`}
      aria-label={`Current theme: ${label}. Click to cycle.`}
    >
      <Icon />
    </button>
  );
}

const compact = window.matchMedia("(max-width: 900px)");

export function MainLayout({ sidebar, children, viewer, showViewer, onView }: MainLayoutProps) {
  const { theme, setTheme } = useTheme();
  const [mobile, setMobile] = useState(compact.matches);
  useEffect(() => {
    const update = () => setMobile(compact.matches);
    compact.addEventListener("change", update);
    return () => compact.removeEventListener("change", update);
  }, []);

  const viewing = !!viewer && showViewer;
  return (
    <div className="flex h-dvh overflow-hidden bg-[var(--color-background)]">
      <aside
        aria-label="Reconstruction settings"
        className={cn(
          "flex w-full shrink-0 flex-col bg-[var(--color-sidebar)] text-[var(--color-foreground)]",
          viewing && (mobile ? "hidden" : "w-80 min-[1281px]:w-[27rem] border-r"),
        )}
      >
        <header className="flex h-12 shrink-0 items-center gap-2 px-3 border-b">
          <img src="./logo.svg" className="size-5" alt="" />
          <h1 className="text-sm font-semibold mr-auto">MRapp</h1>
          {!viewing && viewer && (
            <button
              type="button"
              onClick={onView}
              className="flex h-11 items-center gap-1 px-2 text-sm font-medium text-[var(--color-accent)]"
            >
              {viewer} <ArrowRight size={16} />
            </button>
          )}
          <a
            href="https://github.com/fzimmermann89/mrapp"
            target="_blank"
            rel="noopener noreferrer"
            className="theme-toggle"
            aria-label="MRapp on GitHub"
            title="MRapp on GitHub"
          >
            <Github />
          </a>
          <ThemeToggle theme={theme} setTheme={setTheme} />
        </header>
        <div className="flex-1 overflow-y-auto">{sidebar}</div>
      </aside>
      <Activity mode={viewing ? "visible" : "hidden"}>
        <main className="flex-1 overflow-auto">{children}</main>
      </Activity>
    </div>
  );
}
