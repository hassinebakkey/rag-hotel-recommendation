# Orchestrate a RAG System

**Title:** Orchestrate a RAG System
**Description:** Learn how to implement Retrieval-Augmented Generation (RAG) systems in your apps to enhance the accuracy and relevance of generated responses.

Retrieval-Augmented Generation (RAG) systems combine the power of large language models with efficient retrieval mechanisms to enhance the accuracy and relevance of generated responses. By leveraging LangChain for orchestration and Azure AI Foundry for AI capabilities, you can create a robust pipeline that retrieves relevant information from a dataset and generates coherent responses.

In this exercise, you will go through the steps of setting up your environment, preprocessing data, creating embeddings, and building a vector store, ultimately enabling you to implement a RAG system effectively.

---

## Scenario

Imagine you want to build an app that gives recommendations about hotels in London. The app should have an agent that can not only recommend hotels but also answer users’ questions about them.

You've selected a GPT-4 model to provide generative answers. You now want to put together a RAG system that provides grounding data to the model based on other users’ reviews, guiding the chat’s behavior to give personalized recommendations.

---

## Set Up Your Development Environment

1. **Open Windows Terminal or VS Code Terminal**.

2. **Navigate to your project folder**:

   ```powershell
   cd path\to\your\project\folder
   ```

3. **Create a Python virtual environment and activate it**:

   ```powershell
   python -m venv labenv
   .\labenv\Scripts\Activate.ps1
   ```

4. **Install required Python packages**:

   ```powershell
   pip install python-dotenv langchain-text-splitters langchain-community langchain-openai
   ```

5. **Configure your `.env` file**:
   Open `.env`:

   ```powershell
   code .env
   ```

   Replace the placeholders with your Azure OpenAI service endpoint and API key:

   ```text
   AZURE_OPENAI_ENDPOINT=<your_endpoint>
   AZURE_OPENAI_API_KEY=<your_api_key>
   OPENAI_API_VERSION=2024-08-01-preview
   ```

---

## Run the Application

Run the script:

```powershell
python RAG.py
```

* The application will prompt you:

  ```
  Please enter your question:
  ```
* Example question:

  ```
  Where can I stay in London?
  ```
* You can follow up with more specific questions, and the system will use the RAG approach to provide grounded answers.

---

## Conclusion

In this exercise, you built a typical RAG system with its main components. By using your own documents to inform a model's responses, you provide grounding data used by the LLM when it formulates a response. For an enterprise solution, that means that you can constrain generative AI to your enterprise content.

