"""DSPy Signature Factory — builds dspy.Signature from config."""

import dspy


class SignatureFactory:
    """Builds dspy.Signature classes from config strings or field definitions."""

    @staticmethod
    def from_string(signature_str: str, instruction: str = "") -> type:
        """Parse a string signature like 'question, context -> answer, confidence'.

        Returns a dspy.Signature subclass.
        """
        if "->" not in signature_str:
            raise ValueError(f"Invalid signature format: '{signature_str}'. Expected 'inputs -> outputs'")
        
        # dspy accepts string signatures directly in modules, but for field metadata
        # we need to build a class. For simple cases, return the string (dspy handles it).
        if instruction:
            # Build a class-based signature with docstring
            parts = signature_str.split("->")
            input_names = [f.strip() for f in parts[0].split(",")]
            output_names = [f.strip() for f in parts[1].split(",")]
            
            fields = {}
            for name in input_names:
                fields[name] = dspy.InputField()
            for name in output_names:
                fields[name] = dspy.OutputField()
            
            return type("ConfigSignature", (dspy.Signature,), {
                "__doc__": instruction,
                **fields,
            })
        
        return signature_str

    @staticmethod
    def from_config(config: dict) -> type:
        """Build a Signature from a config dict with fields metadata.

        Config format:
            {
                "signature": "problem, context -> diagnosis, confidence",
                "instruction": "Diagnose the issue...",
                "fields": [
                    {"name": "problem", "description": "The issue"},
                    {"name": "diagnosis", "description": "Root cause"},
                    {"name": "confidence", "description": "high|medium|low"},
                ]
            }
        """
        sig_str = config.get("signature", "")
        instruction = config.get("instruction", "")
        fields_config = config.get("fields", [])

        if not sig_str:
            raise ValueError("Signature config must include 'signature' string")

        if "->" not in sig_str:
            raise ValueError(f"Invalid signature: '{sig_str}'. Expected 'inputs -> outputs'")

        parts = sig_str.split("->")
        input_names = [f.strip() for f in parts[0].split(",")]
        output_names = [f.strip() for f in parts[1].split(",")]

        # Build field descriptions lookup
        field_descs = {f["name"]: f.get("description", "") for f in fields_config}

        # Build class fields
        attrs = {}
        for name in input_names:
            desc = field_descs.get(name, "")
            attrs[name] = dspy.InputField(desc=desc) if desc else dspy.InputField()
        for name in output_names:
            desc = field_descs.get(name, "")
            attrs[name] = dspy.OutputField(desc=desc) if desc else dspy.OutputField()

        attrs["__doc__"] = instruction or f"Process {', '.join(input_names)} to produce {', '.join(output_names)}"

        return type("ConfigSignature", (dspy.Signature,), attrs)
