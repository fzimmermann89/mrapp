import * as React from "react";
import * as LabelPrimitive from "@radix-ui/react-label";
import { Hint } from "./tooltip";
import { cn } from "@/lib/utils";

export const Label = ({ className, ...props }: React.ComponentProps<typeof LabelPrimitive.Root>) => (
  <LabelPrimitive.Root className={cn("text-sm font-medium leading-none peer-disabled:cursor-not-allowed peer-disabled:opacity-70", className)} {...props} />
);

export function SettingLabel({
  htmlFor,
  children,
  hint,
}: {
  htmlFor: string;
  children: React.ReactNode;
  hint?: string | null;
}) {
  const [open, setOpen] = React.useState(false);
  if (!hint) return <Label htmlFor={htmlFor}>{children}</Label>;
  return (
    <Hint text={hint} open={open} onOpenChange={setOpen}>
      <Label
        htmlFor={htmlFor}
        tabIndex={0}
        // a tap shows the hint, which a touch screen cannot hover for
        onClick={(event) => {
          event.preventDefault();
          setOpen(true);
        }}
        className="cursor-help underline decoration-dotted decoration-current/40 underline-offset-4"
      >
        {children}
      </Label>
    </Hint>
  );
}
