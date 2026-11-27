```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__(<p>__start__</p>)
	guard(guard)
	retrieve(retrieve)
	grade(grade)
	rewrite(rewrite)
	rewrite_s(rewrite_s)
	generate(generate)
	check_grounded(check_grounded)
	fallback(fallback)
	__end__(<p>__end__</p>)
	__start__ --> guard;
	check_grounded -. &nbsp;end&nbsp; .-> __end__;
	check_grounded -.-> fallback;
	generate -.-> check_grounded;
	generate -.-> rewrite;
	grade -.-> generate;
	grade -.-> rewrite;
	guard --> retrieve;
	retrieve --> grade;
	rewrite --> retrieve;
	fallback --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
