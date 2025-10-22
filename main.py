import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

def create_llm():
    """Create and return the LLM instance."""
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment variables!")

    return ChatOpenAI(
        model="gpt-4o-mini",
        api_key=api_key,
        temperature=0.7  # Controls creativity (0.0 = deterministic, 1.0 = creative)
    )

def process_ingredients(ingredients):
    """Process and clean the ingredient input."""
    # Remove extra whitespace
    ingredients = ingredients.strip()

    # If ingredients are comma-separated, format them nicely
    if ',' in ingredients:
        ingredient_list = [ingredient.strip() for ingredient in ingredients.split(',')]
        ingredients = ', '.join(ingredient_list)
        print(ingredients)
    return ingredients


def generate_recipes(ingredients):
    """Generate recipes based on ingredients."""
    # Create the LLM instance
    llm = create_llm()

    # Create a prompt template
    recipe_prompt = ChatPromptTemplate.from_template("""
    Based on the following ingredients: {ingredients}

    Please suggest 3 different recipes that can be made using these ingredients.
    For each recipe, provide:
    1. Recipe name
    2. Brief description
    3. Ingredients needed (from the list provided)
    4. Step-by-step cooking instructions
    5. Estimated cooking time
    6. Difficulty level (Easy/Medium/Hard)

    Format each recipe clearly with proper spacing and numbering.
    Make the recipes practical and delicious!

    If some ingredients are missing for a complete recipe, suggest what additional ingredients could be added.
    """)

    # Create a chain: prompt -> LLM -> output parser
    recipe_chain = recipe_prompt | llm | StrOutputParser()

    # Invoke the chain with the ingredients
    return recipe_chain.invoke({"ingredients": ingredients})


def suggest_recipes(ingredients):
    """Main function to suggest recipes from ingredient text."""
    # Process the ingredients
    processed_ingredients = process_ingredients(ingredients)

    # Generate recipes
    recipes = generate_recipes(processed_ingredients)

    return recipes

def display_recipes(recipes, ingredients):
    """Display the recipes in a formatted way."""
    print("=" * 80)
    print("🍳 RECIPE SUGGESTIONS")
    print("=" * 80)
    print(f"🥕 Ingredients: {ingredients}")
    print("=" * 80)
    print(recipes)
    print("=" * 80)

# Example usage
if __name__ == "__main__":
    ingredients_text = input("Enter the ingredients: ")
    recipes = suggest_recipes(ingredients_text)
    display_recipes(recipes, ingredients_text)