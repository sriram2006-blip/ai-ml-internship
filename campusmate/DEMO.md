# Live demonstration (about 6 minutes)

Before: plug in the charger, check `ollama list`, run `streamlit run app.py`, and ask one question to warm up the model.

| Step | Do | Say |
|---|---|---|
| 1 | Show the diagram in README.md | One agent, six tools |
| 2 | Type `hi, I am worried about my exams` | Mood detection changes the answer |
| 3 | `G1 is 8 and I have 12 absences, will I pass?` | Custom-trained model; it lists what it assumed |
| 4 | `make me a 3 day study plan` | It remembers the marks and checks risk first |
| 5 | Upload `data/sample_rules.txt`, ask `what is the minimum attendance according to the document?` | RAG with sources |
| 6 | Ask `what does the document say about football?` | It should say it cannot find it |
| 7 | Upload a photo, ask `what objects are in this photo` | YOLO with OpenCV |
| 8 | `calculate 18 percent of 250` | Tool execution |
| 9 | With the sample file uploaded: `read the attendance rule, check my 60% against it and make me a 3 day study plan`, then open "What the agent did" | The agent plans three steps and runs them in order |
| 10 | Turn on **Live camera**, show a phone, bottle or scissors, ask `what objects can you see` | Real-time vision |
| 11 | `python train_intent.py` | Training the neural network live |

## Questions you may be asked
- **Why a neural network in NumPy?** To show backpropagation itself, not only a library call.
- **What did you train yourself?** The intent network and GradeGuard. YOLO and the LLM are pretrained.
- **How is it an agent?** It decides which tool to run, runs it, and remembers details between turns. For a request with several tasks it plans the steps, runs them in order, passes results on and stops if one fails. It does not re-plan.
