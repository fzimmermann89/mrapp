import type { Field } from "@/algorithms/schema";

export function optionLabel(field: Field, choice: string) {
  return field.labels?.[choice] ?? choice.charAt(0).toUpperCase() + choice.slice(1);
}
