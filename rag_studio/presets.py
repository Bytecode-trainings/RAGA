"""Knowledge-base presets taken from the M2 course PDFs.

"support" is the rag_simple.py knowledge base from "Build Your First RAG";
the other five are the use cases from "Mini RAG Projects". Each preset carries
the tuning the course recommends (chunk size / top-K / persona) plus a small
labelled question set for the Recall@K / MRR evaluation tab.
"""

PRESETS = {
    "support": {
        "slug": "support",
        "title": "Company Support Docs (rag_simple.py)",
        "blurb": "The four-document knowledge base from the first build session.",
        "tags": ["Session 1", "Baseline"],
        "persona": "a helpful support assistant",
        "config": {"max_words": 80, "overlap": 15, "top_k": 2, "strategy": "fixed"},
        "documents": [
            "Our refund policy allows returns within 30 days of purchase. Items must be unused and in original "
            "packaging. Refunds are processed within 5-7 business days to the original payment method.",
            "Shipping is free for orders above $50. Standard shipping takes 3-5 business days. Express shipping "
            "is available for an extra $15 and takes 1-2 business days.",
            "To reset your password, go to Settings > Account > Reset Password. You will receive an email with a "
            "reset link that is valid for 24 hours. If you don't receive the email, check your spam folder.",
            "Our premium plan costs $29/month and includes unlimited projects, priority support, and advanced "
            "analytics. The free plan is limited to 3 projects and community support only.",
        ],
        "questions": [
            "How long do I have to return something?",
            "How much does the premium plan cost?",
            "How do I reset my password?",
            "How do I get my money back?",
            "Do you ship to Antarctica?",
        ],
        "eval": [
            ("What's your refund window?", 0),
            ("How long does express shipping take?", 1),
            ("How do I reset my password?", 2),
            ("What does the premium plan include?", 3),
            ("Is shipping free?", 1),
            ("How many projects on the free plan?", 3),
        ],
    },
    "interview": {
        "slug": "interview",
        "title": "Interview Prep Bot",
        "blurb": "Resume + project notes; answers interview questions about you.",
        "tags": ["Use case 1", "Personal data", "Says 'I don't know'"],
        "persona": "an interview coach helping the candidate rehearse answers about their own experience",
        "config": {"max_words": 80, "overlap": 15, "top_k": 3, "strategy": "fixed"},
        "documents": [
            "I built a food delivery app using React Native and Firebase as my final year project. It supports "
            "real-time order tracking, and I implemented the checkout flow using Razorpay's test API.",
            "I completed a data analytics internship at a logistics startup, where I built dashboards in Power BI "
            "to track delivery delays across three cities, which helped reduce late deliveries by identifying "
            "bottlenecks.",
            "My strongest technical skills are Python, SQL, and React. I'm currently learning about RAG systems "
            "and LLM-based applications as part of an AI training program.",
        ],
        "questions": [
            "Tell me about a project where you worked with real-time data.",
            "What's a project where you handled payments?",
            "What are your strongest skills?",
            "What's your weakest area?",
            "Why should we hire you?",
        ],
        "eval": [
            ("Which project used Razorpay?", 0),
            ("What did you do in your internship?", 1),
            ("Which dashboards tool have you used?", 1),
            ("What programming languages do you know?", 2),
        ],
    },
    "campus": {
        "slug": "campus",
        "title": "College / Campus FAQ",
        "blurb": "Fees, hostel curfew, library and exams in one knowledge base.",
        "tags": ["Use case 2", "Multi-topic", "Retrieval precision"],
        "persona": "a friendly campus helpdesk assistant for students",
        "config": {"max_words": 80, "overlap": 15, "top_k": 3, "strategy": "fixed"},
        "documents": [
            "Semester fees must be paid by the 10th of every semester. A late fee of Rs. 500 applies after this "
            "date. Fees can be paid online through the student portal or in person at the accounts office.",
            "Hostel curfew is 9:30 PM on weekdays and 11:00 PM on weekends. Students returning after curfew must "
            "sign the late-entry register at the security desk.",
            "The central library is open from 8 AM to 10 PM on weekdays. Students can borrow up to 4 books at a "
            "time for a period of 14 days, renewable once if no one else has requested the book.",
            "Internal assessment exams are held in the 7th and 12th week of every semester. Students must carry "
            "their ID card to all examination halls.",
        ],
        "questions": [
            "How many books can I borrow from the library?",
            "Can I enter the hostel at 10 PM on a Saturday?",
            "Can I get into trouble for being late?",
            "When are internal exams held?",
            "What is the late fee?",
        ],
        "eval": [
            ("How many books can I borrow?", 2),
            ("What time is the hostel curfew on weekends?", 1),
            ("What is the fee payment deadline?", 0),
            ("When are internal assessment exams?", 3),
            ("What should I bring to the exam hall?", 3),
            ("What happens if I pay fees late?", 0),
        ],
    },
    "study": {
        "slug": "study",
        "title": "Exam Study Buddy (OS notes)",
        "blurb": "Dense long-form notes — tests chunk-size tuning (50 words, overlap 12).",
        "tags": ["Use case 3", "Long-form", "Chunking skill"],
        "persona": "a patient study partner helping the student revise for an exam, using simple explanations",
        "config": {"max_words": 50, "overlap": 12, "top_k": 3, "strategy": "fixed"},
        "documents": [
            "Operating systems use process scheduling algorithms to decide which process runs next on the CPU. "
            "First-Come-First-Served (FCFS) is the simplest algorithm: processes are executed in the order they "
            "arrive. It is easy to implement but can cause the convoy effect, where short processes wait behind "
            "one long process, increasing average waiting time. Shortest Job First (SJF) reduces average waiting "
            "time by always running the shortest available process next, but it requires knowing job length in "
            "advance and can starve longer processes. Round Robin assigns each process a fixed time slice, called "
            "a time quantum, and cycles through the ready queue, which is fair and works well for time-sharing "
            "systems but adds overhead from frequent context switching if the quantum is too small.",
        ],
        "questions": [
            "Which scheduling algorithm causes the convoy effect and why?",
            "Why does Round Robin add overhead?",
            "What is the downside of Shortest Job First?",
            "What is a time quantum?",
        ],
        "eval": [
            ("What is the convoy effect?", 0),
            ("Why does SJF starve processes?", 0),
        ],
    },
    "ecommerce": {
        "slug": "shop",
        "title": "Mini E-Commerce Support Bot",
        "blurb": "Product, returns, delivery and warranty docs for a backpack store.",
        "tags": ["Use case 4", "Most common in industry"],
        "persona": "a polite customer support agent for an online backpack store",
        "config": {"max_words": 80, "overlap": 15, "top_k": 3, "strategy": "fixed"},
        "documents": [
            "The Everyday Backpack (Product ID: BP-102) is priced at Rs. 1,999. It has a 22-litre capacity, a "
            "padded 15-inch laptop compartment, and is made of water-resistant polyester. Available colors: "
            "black, navy, olive.",
            "Returns are accepted within 15 days of delivery for unused items with original tags. To initiate a "
            "return, go to Orders > Return Item on the app. Refunds are issued to the original payment method "
            "within 5-7 business days.",
            "Standard delivery takes 4-6 business days and costs Rs. 49, free above Rs. 999. Express delivery "
            "(1-2 days) is available in select cities for Rs. 149.",
            "The Everyday Backpack comes with a 1-year manufacturer warranty covering zipper and stitching "
            "defects. It does not cover damage from misuse or normal wear and tear.",
        ],
        "questions": [
            "Does the backpack fit a 15-inch laptop, and what colors does it come in?",
            "If I return the backpack after 20 days, will I get a refund?",
            "How much is express delivery?",
            "Is a broken zipper covered?",
        ],
        "eval": [
            ("What colors is the backpack available in?", 0),
            ("How do I start a return?", 1),
            ("How much does standard delivery cost?", 2),
            ("What does the warranty cover?", 3),
            ("What is the backpack price?", 0),
        ],
    },
    "codedocs": {
        "slug": "codedocs",
        "title": "Code Documentation Assistant",
        "blurb": "The RAG engine's own API docs — RAG for developer tooling.",
        "tags": ["Use case 5", "Technical", "Developer-focused"],
        "persona": "a precise technical assistant explaining this library's API to a developer",
        "config": {"max_words": 60, "overlap": 10, "top_k": 2, "strategy": "fixed"},
        "documents": [
            "chunk_text(text, max_words=80, overlap=15): Splits a string into overlapping word-based chunks. "
            "Returns the original text as a single-item list if it's shorter than max_words. Overlap keeps "
            "context continuous across chunk boundaries so no sentence is fully lost between two chunks.",
            "retrieve(query, top_k=3): Embeds the query using the same vectorizer used on the documents, then "
            "returns the top_k chunks ranked by cosine similarity, each with a 'chunk' and 'score' key.",
            "ask(query, top_k=3): The main entry point. Calls retrieve() internally, builds a grounded prompt "
            "using the retrieved chunks, and returns the model's answer as a plain string. Raises no exception if "
            "no relevant chunks are found; the model is instructed to say so instead.",
        ],
        "questions": [
            "What does overlap do in chunk_text, and why does it matter?",
            "What does the ask() function return if nothing relevant is found?",
            "What keys does retrieve() return?",
        ],
        "eval": [
            ("What does chunk_text return for short text?", 0),
            ("How does retrieve rank chunks?", 1),
            ("Does ask raise an exception?", 2),
        ],
    },
}
