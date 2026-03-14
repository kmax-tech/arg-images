from tqdm import trange
from typing import  Optional
from src.utils.data_utils import get_field, set_field

def run_llm_batched(
    model, 
    dataset, 
    batch_size: int,
    input_field: str = "text",
    output_field: Optional[str] = None,
    dataset_id: str = "eval",
    desc: str = "Running LLM"
):
    """
    Run LLM model on a dataset in batches.
    
    Args:
        model: LLM model instance
        dataset: ArgumentDataset (or compatible object with to_records/update_from_records)
        batch_size: batch size
        input_field: field to read from item for 'text' input to parser/prompt (default: "text")
        output_field: field to write result back to item (optional)
        dataset_id: ID for cache/logging
        desc: Progress bar description
        
    Returns:
        List of results (aligned with dataset items)
    """
    
    # 1. Access Data
    # Support ArgumentDataset or list of dicts
    if hasattr(dataset, "to_records"):
        data_items = dataset.to_records()
    else:
        data_items = dataset # Assume list of dicts
        
    all_results = []
    
    # 2. Batch Loop
    for start in trange(0, len(data_items), batch_size, desc=desc):
        batch = data_items[start : start + batch_size]
        
        # 3. Prepare Tasks
        tasks = []
        for item in batch:
            # Extract input
            # (If model parser expects structured input, we might need more complex mapping)
            
            # Using parser's extraction logic usually:
            if hasattr(model, "parser") and model.parser:
                # Option A: simple extract
                fields = model.parser.extract_fields_from_record(item)
                
                # Option B: if input_field is specific (e.g. "derived.aspects.text"), 
                # we might want to force "text" = that value
                if input_field != "text":
                    val = get_field(item, input_field)
                    if val is not None:
                        fields["text"] = val
                        
            else:
                # Fallback
                fields = {"text": get_field(item, input_field)}

            item_id = (
                item.get("id")
                or item.get("_id")
                or item.get("uuid")
                or item.get("argument_id")
            )
            
            tasks.append({
                **fields,
                "item_id": str(item_id) if item_id else None,
                "dataset_id": dataset_id,
            })
            
        # 4. Run Model
        batch_results = model.run_llm_tasks(
            tasks=tasks,
            desc=None # nested progress bars can be messy, handled by outer trange slightly
        )
        
        # 5. Write Back (Validation/Enrichment)
        batch_outputs = []
        for item, res in zip(batch, batch_results):
            rec_id = item.get("id") or item.get("_id") or item.get("uuid")
            canonical_id = item.get("argument_id") or rec_id
            out = {
                "id": str(canonical_id) if canonical_id is not None else None,
                "argument_id": item.get("argument_id"),
                "prediction": res,
            }
            batch_outputs.append(out)

            if output_field:
                set_field(item, output_field, res)
        
        all_results.extend(batch_outputs)

    # 6. Update Dataset
    if hasattr(dataset, "update_from_records") and output_field:
        dataset.update_from_records(data_items)

    return all_results
