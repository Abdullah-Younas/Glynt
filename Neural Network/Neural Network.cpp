#include <iostream>
#include <random>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <unordered_map>
#include <string>
#include <array>

using namespace std;

unordered_map<char, int> CharacterTokens;
vector<char> TokensToCharacter;
string book;

vector<int> BookTokens;

void TokenizeBook(){
	for (char character : book){
		auto token = CharacterTokens.find(character);

		if (token != CharacterTokens.end())
		{
			BookTokens.push_back(token->second);
		}
	}
}

void AssigningCharTokens()
{
    int index = 0;

    for (char character : book)
    {
        if (CharacterTokens.find(character) == CharacterTokens.end())
        {
            CharacterTokens[character] = index;
            TokensToCharacter.push_back(character);

            index++;
        }
    }
}

void ReadingTrainingText()
{
    ifstream my_file("training.txt");

    if (!my_file.is_open()) {
        cerr << "Error: Could not open the file." << endl;
        return;
    }

    book.assign(
        (istreambuf_iterator<char>(my_file)),
        istreambuf_iterator<char>()
    );

    my_file.close();
}

int main()
{

	const int ContextLength = 4;
	
    ReadingTrainingText();
    AssigningCharTokens();
	TokenizeBook();

	array<int, ContextLength> input;
	array<int, ContextLength> target;

	cout << "Vocabulary size: " << CharacterTokens.size() << endl;
    cout << "Book token count: " << BookTokens.size() << endl;

    for (int i = 0; i < BookTokens.size() - ContextLength; i++)
    {
		for (int j = 0; j < ContextLength; j++){
			input[j] = BookTokens[i + j];
			target[j] = BookTokens[i + j + 1];
		}

        for (int j = 0; j < ContextLength; j++)
	    {
	        cout << input[j] << " ";
	    }

	    cout << " -> ";

	    for (int j = 0; j < ContextLength; j++)
	    {
	        cout << target[j] << " ";
	    }

	    cout << endl;
    }

    return 0;
}
