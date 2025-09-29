import click

@click.group()
def cli():
    """Main CLI entry point."""
    pass

@click.command
@click.option('-n', 'name')
def hello(name):
    print(f"Hello, {name}!")

@click.command
@click.option ('-n', 'number', type=int)
def add_4(number):
    print(number+4)

cli.add_command(hello)
cli.add_command(add_4)

if __name__ == "__main__":
    cli()