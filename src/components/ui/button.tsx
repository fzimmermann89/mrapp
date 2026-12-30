import type * as React from "react";
import { cn } from "@/lib/utils";

const variants = {
  default: "bg-[var(--color-primary)] text-[var(--color-primary-foreground)] hover:bg-[var(--color-primary)]/90",
  outline: "border border-[var(--color-input)] bg-[var(--color-background)] hover:bg-[var(--color-muted)] hover:text-[var(--color-foreground)]",
  ghost: "hover:bg-[var(--color-muted)] hover:text-[var(--color-foreground)]",
};
const sizes = { default: "h-9 px-4 py-2", sm: "h-8 px-3 text-xs" };

export const Button = ({
  className,
  variant = "default",
  size = "default",
  ...props
}: React.ComponentProps<"button"> & { variant?: keyof typeof variants; size?: keyof typeof sizes }) => (
  <button
    className={cn(
      "inline-flex items-center justify-center gap-2 whitespace-nowrap text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-ring)] focus-visible:ring-offset-2 disabled:pointer-events-none disabled:opacity-50 [&_svg]:pointer-events-none [&_svg]:size-4 [&_svg]:shrink-0 rounded-[var(--radius-md)]",
      variants[variant],
      sizes[size],
      className
    )}
    {...props}
  />
);
