import { type ReactNode, useEffect, useState } from "react";
import { Sun, Moon, Monitor, Menu, X } from "lucide-react";
import { PortalContainer } from "@/components/ui/select";

interface MainLayoutProps {
  /** The reconstruction form. On small screens it is a drawer. */
  sidebar: ReactNode;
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

export function JobsButton() {
  return (
    <button type="button" popoverTarget="jobs" aria-label="Open settings" className="jobs-toggle">
      <Menu size={19} />
    </button>
  );
}

export function MainLayout({ sidebar, children }: MainLayoutProps) {
  const { theme, setTheme } = useTheme();
  const [drawer, setDrawer] = useState(compact.matches);
  const [aside, setAside] = useState<HTMLElement | null>(null);

  useEffect(() => {
    const update = () => setDrawer(compact.matches);
    compact.addEventListener("change", update);
    return () => compact.removeEventListener("change", update);
  }, []);

  return (
    <div className="flex h-dvh overflow-hidden bg-[var(--color-background)]">
      <aside
        ref={setAside}
        id="jobs"
        popover={drawer ? "manual" : undefined}
        aria-label="Reconstruction settings"
        className="w-[27rem] sidebar-responsive shrink-0 border-r bg-[var(--color-sidebar)] text-[var(--color-foreground)] flex-col"
      >
        <header className="flex h-11 shrink-0 items-center gap-1 px-2.5 border-b">
          <img src="./logo.svg" className="size-5" alt="" />
          <h1 className="text-sm font-semibold mr-auto">MRapp</h1>
          <ThemeToggle theme={theme} setTheme={setTheme} />
          {drawer && (
            <button type="button" popoverTarget="jobs" popoverTargetAction="hide" aria-label="Close settings" className="jobs-toggle">
              <X size={18} />
            </button>
          )}
        </header>
        <div className="flex-1 overflow-y-auto">
          <PortalContainer value={drawer ? aside : null}>{sidebar}</PortalContainer>
        </div>
        {/* Only a tap beside the drawer closes it, not one that ends a choice inside it. */}
        {drawer && <button type="button" popoverTarget="jobs" popoverTargetAction="hide" aria-label="Close settings" tabIndex={-1} className="drawer-scrim" />}
      </aside>
      <main className="flex-1 overflow-auto">{children}</main>
    </div>
  );
}
