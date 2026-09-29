import { Trash2 } from "lucide-react";
import type { SchemaField, TaskSchema } from "../types";

const FIELD_TYPES: SchemaField["type"][] = ["string", "integer", "number", "boolean"];

function newField(): SchemaField {
  return { _id: Math.random().toString(36).slice(2, 10), name: "", type: "string", description: "" };
}

function FieldRow({
  field,
  onChange,
  onDelete,
}: {
  field: SchemaField;
  onChange: (f: SchemaField) => void;
  onDelete: () => void;
}) {
  return (
    <div className="field-row">
      <input
        placeholder="field_name"
        value={field.name}
        onChange={(e) => onChange({ ...field, name: e.target.value })}
      />
      <select
        value={field.type}
        onChange={(e) => onChange({ ...field, type: e.target.value as SchemaField["type"] })}
      >
        {FIELD_TYPES.map((t) => (
          <option key={t} value={t}>
            {t}
          </option>
        ))}
      </select>
      <input
        placeholder="description"
        value={field.description}
        onChange={(e) => onChange({ ...field, description: e.target.value })}
      />
      <button className="icon-button" onClick={onDelete} aria-label="Remove field">
        <Trash2 size={14} />
      </button>
    </div>
  );
}

export function SchemaEditor({
  schema,
  onChange,
}: {
  schema: TaskSchema;
  onChange: (s: TaskSchema) => void;
}) {
  return (
    <div className="schema-editor">
      <label className="checkbox-row">
        <input
          type="checkbox"
          checked={schema.is_list}
          onChange={(e) => onChange({ ...schema, is_list: e.target.checked })}
        />
        This task produces a list of repeated records (a table)
      </label>

      <p className="field-caption">{schema.is_list ? "Table / record fields" : "Fields"}</p>
      {schema.fields.map((f) => (
        <FieldRow
          key={f._id}
          field={f}
          onChange={(nf) => onChange({ ...schema, fields: schema.fields.map((x) => (x._id === f._id ? nf : x)) })}
          onDelete={() => onChange({ ...schema, fields: schema.fields.filter((x) => x._id !== f._id) })}
        />
      ))}
      <button className="btn btn-sm" onClick={() => onChange({ ...schema, fields: [...schema.fields, newField()] })}>
        ➕ Add field
      </button>

      {schema.is_list && (
        <>
          <hr />
          <p className="field-caption">
            Additional whole-response fields (not part of the table — e.g. a summary or next steps)
          </p>
          {schema.extra_fields.map((f) => (
            <FieldRow
              key={f._id}
              field={f}
              onChange={(nf) =>
                onChange({ ...schema, extra_fields: schema.extra_fields.map((x) => (x._id === f._id ? nf : x)) })
              }
              onDelete={() =>
                onChange({ ...schema, extra_fields: schema.extra_fields.filter((x) => x._id !== f._id) })
              }
            />
          ))}
          <button
            className="btn btn-sm"
            onClick={() => onChange({ ...schema, extra_fields: [...schema.extra_fields, newField()] })}
          >
            ➕ Add extra field
          </button>
        </>
      )}
    </div>
  );
}