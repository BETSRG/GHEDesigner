import type { FieldProps } from "@rjsf/utils";
import { useEffect, useRef, useState } from "react";

const formatValues = (value: unknown) =>
  Array.isArray(value) ? value.join("\n") : "";

const parseValues = (text: string) => text.split(/[\s,]+/).filter(Boolean).map(Number);

export function CompactNumberArrayField({ fieldPathId, formData, name, onChange, required, schema }: FieldProps) {
  const formatted = formatValues(formData);
  const lastValues = useRef(formatted);
  const [text, setText] = useState(formatted);
  useEffect(() => {
    if (formatted !== lastValues.current) {
      lastValues.current = formatted;
      setText(formatted);
    }
  }, [formatted]);
  const values = parseValues(text);
  const invalid = !values.every(Number.isFinite);
  const label = schema.title ?? name ?? "Numeric values";
  const inputId = fieldPathId.name ?? name ?? "numeric_values";

  return (
    <div className="form-group compact-array-field">
      <label htmlFor={inputId}>
        {label}{required ? " *" : ""}
      </label>
      {schema.description && <p className="field-description">{schema.description}</p>}
      <textarea
        id={inputId}
        rows={10}
        value={text}
        aria-invalid={invalid}
        aria-describedby={invalid ? `${inputId}-error` : undefined}
        placeholder="Enter one numeric value per line, or separate values with commas."
        onChange={(event) => {
          const nextText = event.target.value;
          setText(nextText);
          const nextValues = parseValues(nextText);
          if (nextValues.every(Number.isFinite)) {
            lastValues.current = formatValues(nextValues);
            onChange(nextValues, fieldPathId.path);
          }
        }}
      />
      <div className="compact-array-summary">
        <span>{values.length} values</span>
        {invalid && <strong id={`${inputId}-error`}>Every entry must be a finite number.</strong>}
      </div>
    </div>
  );
}
