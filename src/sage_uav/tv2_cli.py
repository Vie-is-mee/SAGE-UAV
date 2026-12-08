"""Run TV2 B1/B2 toy comparisons without GPU; real metrics require human labels/GFL."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from .labels import refine_labels,unflip_predictions,compare_reference
from .mixing import build_schedule

def save_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

def save_csv(path,rows,columns):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(row[k]) if isinstance(row.get(k),(list,dict)) else row.get(k) for k in columns})

def run_refine(args):
    data=json.loads(Path(args.input).read_text(encoding="utf-8"))
    flips=data.get("flipped_predictions")
    if "flipped_predictions_raw" in data:
        if flips is not None:raise ValueError("cannot give both raw and transformed flips")
        flips=unflip_predictions(data["flipped_predictions_raw"],data["image_width"])
    modes=["lr_proxy","scale_only","stability_only","full"] if args.mode=="all" else [args.mode]
    rows=[]
    for mode in modes:
        output=refine_labels(data["layout"],data["predictions"],flips,mode=mode,image_id=data.get("image_id","unknown"))
        folder=Path(args.out)/mode
        save_json(folder/"decisions.json",output)
        save_csv(folder/"label_decisions.csv",output["decisions"],
                 ["image_id","index","class_id","old_box","new_box","size","confidence","match","center_error","consistency","stable","action","reason"])
        row=dict(mode=mode,**output["counts"])
        if "human_verified_boxes" in data or "reference_boxes" in data:
            human="human_verified_boxes" in data
            result=compare_reference(data["layout"],output,data["human_verified_boxes"] if human else data["reference_boxes"])
            result["reference_origin"]="human_verified" if human else data.get("reference_origin","toy")
            save_json(folder/"reference_eval.json",result)
            row.update(precision=result["after"]["precision"],recall=result["after"]["recall"],f1=result["after"]["f1"])
        rows.append(row)
    save_csv(Path(args.out)/"comparison.csv",rows,["mode","KEEP","ADJUST","REVIEW","precision","recall","f1"])
    print(json.dumps(rows,ensure_ascii=False,indent=2))

def run_mix(args):
    data=json.loads(Path(args.input).read_text(encoding="utf-8"))
    modes=["fixed","quality_only","curriculum_only","full"] if args.mode=="all" else [args.mode]
    rows=[]
    for mode in modes:
        output=build_schedule(data["real_image_ids"],data["synthetic"],epochs=args.epochs,
                              steps_per_epoch=args.steps,batch_size=args.batch_size,
                              mode=mode,fixed_ratio=args.fixed_ratio,min_quality=args.min_quality,
                              seed=args.seed,allow_demo=args.demo)
        folder=Path(args.out)/mode
        save_json(folder/"schedule.json",output)
        save_csv(folder/"schedule.csv",output["epoch_summary"],["epoch","synthetic_samples","real_samples","total_samples","synthetic_fraction"])
        save_csv(folder/"quality_weights.csv",output["quality_weights"],["image_id","label_quality","consistency","class_balance","quality","accepted","weight","stage","times_selected"])
        rows.append(dict(mode=mode,optimizer_steps=output["total_optimizer_steps"],synthetic_sample_budget=output["synthetic_sample_budget"],
                         quality_eligible=output["quality_eligible"],quality_rejected=output["quality_rejected"],
                         quality_below_threshold=output["quality_below_threshold"],APs=None,mAP=None))
    save_csv(Path(args.out)/"comparison.csv",rows,["mode","optimizer_steps","synthetic_sample_budget","quality_eligible","quality_rejected","quality_below_threshold","APs","mAP"])
    print(json.dumps(rows,ensure_ascii=False,indent=2))

def main():
    p=argparse.ArgumentParser(description="SAGE-UAV TV2: B1 label audit + B2 synthetic schedule")
    subs=p.add_subparsers(dest="command",required=True)
    a=subs.add_parser("refine")
    a.add_argument("--input",required=True);a.add_argument("--out",required=True)
    a.add_argument("--mode",choices=["all","lr_proxy","scale_only","stability_only","full"],default="all")
    a.set_defaults(run=run_refine)
    b=subs.add_parser("mix")
    b.add_argument("--input",required=True);b.add_argument("--out",required=True)
    b.add_argument("--mode",choices=["all","real_only","fixed","quality_only","curriculum_only","full","cooloff"],default="all")
    b.add_argument("--epochs",type=int,default=12);b.add_argument("--steps",type=int,default=100)
    b.add_argument("--batch-size",type=int,default=2);b.add_argument("--seed",type=int,default=42)
    b.add_argument("--fixed-ratio",type=float,default=.3);b.add_argument("--min-quality",type=float,default=.65)
    b.add_argument("--demo",action="store_true",help="Permit toy demo_train split; forbidden in real data")
    b.set_defaults(run=run_mix)
    args=p.parse_args();args.run(args)

if __name__=="__main__":main()
