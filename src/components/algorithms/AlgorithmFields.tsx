import { Controller, useFormContext } from "react-hook-form";
import { Input } from "@/components/ui/input";
import { SettingLabel } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { type AlgorithmInfo } from "@/algorithms/schema";
import { optionLabel } from "./registry";

interface Props {
  algorithm: AlgorithmInfo;

  embeddedTrajectory: boolean;
}

export function AlgorithmFields({ algorithm, embeddedTrajectory }: Props) {
  const { control, register } = useFormContext();
  const preprocessing = algorithm.fields.filter((field) => field.group === "preprocessing");
  const specific = algorithm.fields.filter((field) => field.group === "solver");
  function renderField(parameter: AlgorithmInfo["fields"][number]) {
    const { key, title, type, enum: choices, minimum, maximum, description } = parameter;
    const name = `params.${key}`;
    const numeric = type === "integer" || type === "number";
    return (
      <div key={key} className="min-w-0 space-y-1.5">
        <SettingLabel
          htmlFor={name}
          hint={
            embeddedTrajectory && key === "trajectory_calculator"
              ? "MR2 files already contain the sample coordinates."
              : description
          }
        >
          {title}
        </SettingLabel>
        {embeddedTrajectory && key === "trajectory_calculator" ? (
          <Input id={name} value="From MR2 file" readOnly />
        ) : choices ? (
          <Controller
            control={control}
            name={name}
            render={({ field }) => (
              <Select onValueChange={field.onChange} value={field.value}>
                <SelectTrigger id={name}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {choices.map((choice) => (
                    <SelectItem key={choice} value={choice}>
                      {optionLabel(parameter, choice)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          />
        ) : type === "boolean" ? (
          <input id={name} type="checkbox" {...register(name)} />
        ) : (
          <Input
            id={name}
            type={numeric ? "number" : "text"}
            required={numeric}
            step={type === "integer" ? 1 : "any"}
            min={minimum ?? undefined}
            max={maximum ?? undefined}
            {...register(name, { valueAsNumber: numeric })}
          />
        )}
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 gap-x-4 gap-y-3 @sm:grid-cols-2">
      {preprocessing.map(renderField)}
      {specific.map(renderField)}
    </div>
  );
}
